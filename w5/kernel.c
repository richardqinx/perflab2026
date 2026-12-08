#include "kernel.h"
#include <pthread.h>
#include <stdlib.h>

#define NT 4

struct job
{
  const uint8_t *c;
  const uint32_t *ta;
  const uint32_t *tb;
  const uint64_t *table;
  uint32_t *a;
  uint32_t *b;
  long begin;
  long end;
};

static inline uint32_t
serial (const uint8_t *c, long n, const uint32_t *ta, const uint32_t *tb,
        uint32_t y, uint32_t *out)
{
  for (long i = 0; i < n; i++)
    {
      unsigned x = c[i];
      y = ta[x] * y + tb[x];
      if ((i + 1) % STRIDE == 0)
        {
          out[i / STRIDE] = y;
        }
    }
  return y;
}

static inline void
compute5 (const struct job *w, long block)
{
  const uint8_t *c = w->c + block * STRIDE;
  const uint64_t *table = w->table;
  uint32_t a0 = 1, b0 = 0;
  uint32_t a1 = 1, b1 = 0;
  uint32_t a2 = 1, b2 = 0;
  uint32_t a3 = 1, b3 = 0;
  uint32_t a4 = 1, b4 = 0;

#pragma clang loop vectorize(disable) interleave(disable)
  for (int i = 0; i < STRIDE; i += 2)
    {
      unsigned x0 = c[i] | ((unsigned)c[i + 1] << 8);
      uint64_t pq0 = table[x0];
      uint32_t p0 = (uint32_t)pq0;
      uint32_t q0 = (uint32_t)(pq0 >> 32);
      a0 *= p0;
      b0 = b0 * p0 + q0;

      unsigned x1 = c[STRIDE + i] | ((unsigned)c[STRIDE + i + 1] << 8);
      uint64_t pq1 = table[x1];
      uint32_t p1 = (uint32_t)pq1;
      uint32_t q1 = (uint32_t)(pq1 >> 32);
      a1 *= p1;
      b1 = b1 * p1 + q1;

      unsigned x2 = c[2 * STRIDE + i] | ((unsigned)c[2 * STRIDE + i + 1] << 8);
      uint64_t pq2 = table[x2];
      uint32_t p2 = (uint32_t)pq2;
      uint32_t q2 = (uint32_t)(pq2 >> 32);
      a2 *= p2;
      b2 = b2 * p2 + q2;

      unsigned x3 = c[3 * STRIDE + i] | ((unsigned)c[3 * STRIDE + i + 1] << 8);
      uint64_t pq3 = table[x3];
      uint32_t p3 = (uint32_t)pq3;
      uint32_t q3 = (uint32_t)(pq3 >> 32);
      a3 *= p3;
      b3 = b3 * p3 + q3;

      unsigned x4 = c[4 * STRIDE + i] | ((unsigned)c[4 * STRIDE + i + 1] << 8);
      uint64_t pq4 = table[x4];
      uint32_t p4 = (uint32_t)pq4;
      uint32_t q4 = (uint32_t)(pq4 >> 32);
      a4 *= p4;
      b4 = b4 * p4 + q4;
    }

  w->a[block] = a0;
  w->b[block] = b0;
  w->a[block + 1] = a1;
  w->b[block + 1] = b1;
  w->a[block + 2] = a2;
  w->b[block + 2] = b2;
  w->a[block + 3] = a3;
  w->b[block + 3] = b3;
  w->a[block + 4] = a4;
  w->b[block + 4] = b4;
}

static void *
worker (void *arg)
{
  struct job *w = arg;
  long block = w->begin;

  /* Advance five independent affine recurrences. */
  for (; w->end - block >= 5; block += 5)
    {
      compute5 (w, block);
    }

  for (; block < w->end; block++)
    {
      uint32_t a = 1, b = 0;
      const uint8_t *p = w->c + block * STRIDE;

      for (int i = 0; i < STRIDE; i++)
        {
          unsigned x = p[i];
          a *= w->ta[x];
          b = b * w->ta[x] + w->tb[x];
        }
      w->a[block] = a;
      w->b[block] = b;
    }
  return NULL;
}

uint32_t
run_kernel (const uint8_t *c, long n, const uint32_t ta[256],
            const uint32_t tb[256], uint32_t y0, uint32_t *out)
{
  if (n < 16 * STRIDE)
    {
      return serial (c, n, ta, tb, y0, out);
    }

  long blocks = n / STRIDE;
  uint32_t *a = malloc ((size_t)blocks * sizeof (*a));
  uint32_t *b = malloc ((size_t)blocks * sizeof (*b));
  uint64_t *table = malloc (65536 * sizeof (*table));

  if (!a || !b || !table)
    {
      free (a);
      free (b);
      free (table);
      return serial (c, n, ta, tb, y0, out);
    }

  /* The table contains the composition for each ordered byte pair. */
  for (unsigned z = 0; z < 256; z++)
    {
      for (unsigned x = 0; x < 256; x++)
        {
          uint32_t p = ta[z] * ta[x];
          uint32_t q = ta[z] * tb[x] + tb[z];
          table[(z << 8) | x] = ((uint64_t)q << 32) | p;
        }
    }

  pthread_t threads[NT - 1];
  struct job jobs[NT];
  int started[NT - 1] = { 0 };

  for (int t = 0; t < NT; t++)
    {
      jobs[t] = (struct job){ c,
                              ta,
                              tb,
                              table,
                              a,
                              b,
                              (blocks / NT) * t + ((blocks % NT) * t) / NT,
                              (blocks / NT) * (t + 1)
                                  + ((blocks % NT) * (t + 1)) / NT };
    }

  for (int t = 0; t < NT - 1; t++)
    {
      if (pthread_create (&threads[t], NULL, worker, &jobs[t]) == 0)
        {
          started[t] = 1;
        }
      else
        {
          worker (&jobs[t]);
        }
    }

  worker (&jobs[NT - 1]);

  for (int t = 0; t < NT - 1; t++)
    {
      if (started[t])
        {
          pthread_join (threads[t], NULL);
        }
    }

  /* Apply the block transforms in their original order. */
  uint32_t y = y0;

  for (long k = 0; k < blocks; k++)
    {
      y = a[k] * y + b[k];
      out[k] = y;
    }

  for (long i = blocks * STRIDE; i < n; i++)
    {
      y = ta[c[i]] * y + tb[c[i]];
    }

  free (table);
  free (a);
  free (b);

  return y;
}
