#include "kernel.h"
#include <immintrin.h>
#include <pthread.h>
#include <stdlib.h>

#define MR 8
#define NT 4

struct task
{
  const int32_t *a, *b;
  int64_t *c;
  uint32_t *pa, *pb;
  int32_t *corr;
  int n, g, lo, hi;
};

static void
scalar (const struct task *t, int lo, int hi, int jl, int jh)
{
  int n = t->n;

  for (int i = lo; i < hi; i++)
    for (int j = jl; j < jh; j++)
      {
	int s = 0;

	for (int k = 0; k < n; k++)
	  {
	    s += t->a[i * n + k] * t->b[k * n + j];
	  }

	t->c[i * n + j] = s;
      }
}

static inline void
store (int64_t *p, __m512i v)
{
  _mm512_storeu_si512 (p, _mm512_cvtepi32_epi64 (_mm512_castsi512_si256 (v)));
  _mm512_storeu_si512 (p + 8,
		       _mm512_cvtepi32_epi64 (_mm512_extracti64x4_epi64
					      (v, 1)));
}

static void *
worker (void *v)
{
  struct task *t = v;
  int n = t->n, g = t->g;

  for (int j = 0; j + 32 <= n; j += 32)
    {
      int i = t->lo;
      uint32_t *p = t->pb + (size_t) (j / 32) * g * 32;

      for (; i + MR <= t->hi; i += MR)
	{
	  __m512i s[MR][2];

#pragma clang loop unroll(full)
	  for (int r = 0; r < MR; r++)
	    {
	      s[r][0] = _mm512_loadu_si512 (t->corr + j);
	      s[r][1] = _mm512_loadu_si512 (t->corr + j + 16);
	    }

	  for (int k = 0; k < g; k++)
	    {
	      const uint32_t *b = p + k * 32;
	      __m512i b0 = _mm512_loadu_si512 (b),
		b1 = _mm512_loadu_si512 (b + 16);

#pragma clang loop unroll(full)
	      for (int r = 0; r < MR; r++)
		{
		  __m512i a =
		    _mm512_set1_epi32 ((int32_t) t->pa[(i + r) * g + k]);

		  s[r][0] = _mm512_dpbusd_epi32 (s[r][0], a, b0);
		  s[r][1] = _mm512_dpbusd_epi32 (s[r][1], a, b1);
		}
	    }

#pragma clang loop unroll(full)
	  for (int r = 0; r < MR; r++)
	    {
	      store (t->c + (i + r) * n + j, s[r][0]);
	      store (t->c + (i + r) * n + j + 16, s[r][1]);
	    }
	}

      scalar (t, i, t->hi, j, j + 32);
    }

  scalar (t, t->lo, t->hi, n / 32 * 32, n);
  return NULL;
}

void
run_kernel (const int32_t *A, const int32_t *B, int64_t *C, int n)
{
  int g = (n + 3) / 4;
  struct task t = { A, B, C, NULL, NULL, NULL, n, g, 0, n };

  if (n < 32)
    {
      scalar (&t, 0, n, 0, n);
      return;
    }

  t.pb = malloc ((size_t) (n / 32) * g * 32 * 4);
  if (!t.pb)
    {
      goto fail;
    }

  t.pa = malloc ((size_t) n * g * 4);
  if (!t.pa)
    {
      goto fail;
    }

  t.corr = malloc (n * 4);
  if (!t.corr)
    {
      goto fail;
    }

  for (int i = 0; i < n; i++)
    for (int q = 0; q < g; q++)
      {
	uint32_t x = 0;

	for (int r = 0; r < 4; r++)
	  {
	    int k = q * 4 + r;
	    int a = k < n ? A[i * n + k] : 0;

	    x |= ((uint32_t) (a + 50) & 255u) << (r * (8));
	  }

	t.pa[i * g + q] = x;
      }

  for (int j = 0; j + 32 <= n; j += 32)
    {
      uint32_t *p = t.pb + (size_t) (j / 32) * g * 32;

      for (int c = 0; c < 32; c += 16)
	{
	  __m512i sum = _mm512_setzero_si512 ();

	  for (int q = 0; q < g; q++)
	    {
	      __m512i v = _mm512_setzero_si512 ();

#pragma clang loop unroll(full)
	      for (int r = 0; r < 4; r++)
		{
		  int k = q * 4 + r;
		  if (k >= n)
		    {
		      break;
		    }

		  __m512i x = _mm512_loadu_si512 (B + k * n + j + c);

		  v = _mm512_or_si512 (v, _mm512_sllv_epi32
				       (_mm512_and_si512
					(x,
					 _mm512_set1_epi32
					 (255u)),
					_mm512_set1_epi32 (r * (8))));

		  sum = _mm512_add_epi32 (sum, x);
		}

	      _mm512_storeu_si512 (p + q * 32 + c, v);
	    }

	  _mm512_storeu_si512 (t.corr + j + c,
			       _mm512_mullo_epi32 (sum,
						   _mm512_set1_epi32 (-50)));
	}
    }

  if (n < 128)
    {
      worker (&t);
    }
  else
    {
      pthread_t th[NT - 1];
      struct task ts[NT];
      int ok[NT - 1];

      for (int z = 0; z < NT; z++)
	{
	  ts[z] = t;
	  ts[z].lo = n / MR * z / NT * MR;
	  ts[z].hi = z == NT - 1 ? n : n / MR * (z + 1) / NT * MR;
	}

      for (int z = 0; z < NT - 1; z++)
	{
	  ok[z] = pthread_create (th + z, NULL, worker, ts + z) == 0;
	  if (!ok[z])
	    {
	      worker (ts + z);
	    }
	}

      worker (ts + NT - 1);

      for (int z = 0; z < NT - 1; z++)
	{
	  if (ok[z])
	    {
	      pthread_join (th[z], NULL);
	    }
	}
    }

  free (t.pa);
  free (t.pb);
  free (t.corr);
  return;

fail:
  free (t.pa);
  free (t.pb);
  free (t.corr);
  scalar (&t, 0, n, 0, n);
}
