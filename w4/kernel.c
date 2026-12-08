#include "kernel.h"
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define NT 4
#define CHUNK 1024
#define BUCKET_SIZE 64

struct task_pool
{
  const uint32_t *a;
  long n;
  _Atomic long next;
};

struct worker_arg
{
  struct task_pool *pool;
  uint64_t sum;
};

static inline __m512i
step (__m512i v)
{
  const __m512i mul = _mm512_set1_epi64 (6364136223846793005ull);
  const __m512i add = _mm512_set1_epi64 (1442695040888963407ull);

  v = _mm512_add_epi64 (_mm512_mullo_epi64 (v, mul), add);
  return _mm512_xor_si512 (v, _mm512_srli_epi64 (v, 29));
}

static inline __m512i
load8 (const uint32_t *a)
{
  return _mm512_cvtepu32_epi64 (_mm256_loadu_si256 ((const __m256i *)a));
}

/* All 64 elements have the same iteration count.  */
static inline uint64_t
compute64 (const uint32_t *a, unsigned count)
{
  __m512i v0 = load8 (a);
  __m512i v1 = load8 (a + 8);
  __m512i v2 = load8 (a + 16);
  __m512i v3 = load8 (a + 24);
  __m512i v4 = load8 (a + 32);
  __m512i v5 = load8 (a + 40);
  __m512i v6 = load8 (a + 48);
  __m512i v7 = load8 (a + 56);

  for (unsigned t = 0; t < count; t++)
    {
      v0 = step (v0);
      v1 = step (v1);
      v2 = step (v2);
      v3 = step (v3);
      v4 = step (v4);
      v5 = step (v5);
      v6 = step (v6);
      v7 = step (v7);
    }

  v0 = _mm512_add_epi64 (v0, v1);
  v0 = _mm512_add_epi64 (v0, v2);
  v0 = _mm512_add_epi64 (v0, v3);
  v0 = _mm512_add_epi64 (v0, v4);
  v0 = _mm512_add_epi64 (v0, v5);
  v0 = _mm512_add_epi64 (v0, v6);
  v0 = _mm512_add_epi64 (v0, v7);

  return (uint64_t)_mm512_reduce_add_epi64 (v0);
}

static void *
worker (void *arg)
{
  struct worker_arg *w = arg;
  struct task_pool *pool = w->pool;
  const uint32_t *a = pool->a;
  long n = pool->n;
  uint64_t sum = 0;

  /* Private buckets indexed by the high eight bits.  */
  uint32_t buf[256][BUCKET_SIZE];
  unsigned used[256] = { 0 };

  for (;;)
    {
      long begin = atomic_fetch_add_explicit (&pool->next, CHUNK,
                                              memory_order_relaxed);
      if (begin >= n)
        {
          break;
        }

      long len = n - begin < CHUNK ? n - begin : CHUNK;

      for (long i = begin; i < begin + len; i++)
        {
          uint32_t x = a[i];
          unsigned b = x >> 24;
          unsigned pos = used[b];

          buf[b][pos] = x;
          if (++pos == BUCKET_SIZE)
            {
              sum += compute64 (buf[b], b + 1);
              pos = 0;
            }
          used[b] = pos;
        }
    }

  /* Flush incomplete buckets without reading uninitialized elements.  */
  for (unsigned b = 0; b < 256; b++)
    {
      unsigned j = 0;

      for (; used[b] - j >= 8; j += 8)
        {
          __m512i v = load8 (buf[b] + j);

          for (unsigned t = 0; t <= b; t++)
            {
              v = step (v);
            }

          sum += (uint64_t)_mm512_reduce_add_epi64 (v);
        }

      for (; j < used[b]; j++)
        {
          sum += elem (buf[b][j]);
        }
    }

  w->sum = sum;
  return NULL;
}

uint64_t
run_kernel (const uint32_t *a, long n)
{
  struct task_pool pool = { .a = a, .n = n, .next = 0 };

  pthread_t threads[NT - 1];
  struct worker_arg args[NT];
  int created = 0;

  for (int t = 0; t < NT; t++)
    {
      args[t].pool = &pool;
      args[t].sum = 0;
    }

  for (; created < NT - 1; created++)
    {
      if (pthread_create (&threads[created], NULL, worker, &args[created])
          != 0)
        {
          break;
        }
    }

  worker (&args[NT - 1]);

  for (int t = 0; t < created; t++)
    {
      pthread_join (threads[t], NULL);
    }

  uint64_t sum = 0;

  for (int t = 0; t < NT; t++)
    {
      sum += args[t].sum;
    }
  return sum;
}
