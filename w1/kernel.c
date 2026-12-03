#include "kernel.h"
#include <stdint.h>
#include <immintrin.h>

static inline uint_fast64_t
sum_row (const uint_fast8_t *row, int m)
{
  const __m512i zero = _mm512_setzero_si512 ();

  __m512i acc0 = zero;
  __m512i acc1 = zero;
  __m512i acc2 = zero;
  __m512i acc3 = zero;

  int j = 0;

  for (; j + 255 < m; j += 256)
    {
      __m512i v0 = _mm512_loadu_si512 (row + j);
      __m512i v1 = _mm512_loadu_si512 (row + j + 64);
      __m512i v2 = _mm512_loadu_si512 (row + j + 128);
      __m512i v3 = _mm512_loadu_si512 (row + j + 192);

      acc0 = _mm512_add_epi64 (acc0, _mm512_sad_epu8 (v0, zero));
      acc1 = _mm512_add_epi64 (acc1, _mm512_sad_epu8 (v1, zero));
      acc2 = _mm512_add_epi64 (acc2, _mm512_sad_epu8 (v2, zero));
      acc3 = _mm512_add_epi64 (acc3, _mm512_sad_epu8 (v3, zero));
    }

  __m512i acc = _mm512_add_epi64 (_mm512_add_epi64 (acc0, acc1),
				  _mm512_add_epi64 (acc2, acc3));
  for (; j + 63 < m; j += 64)
    {
      __m512i v = _mm512_loadu_si512 (row + j);
      acc = _mm512_add_epi64 (acc, _mm512_sad_epu8 (v, zero));
    }

  uint64_t sum = _mm512_reduce_add_epi64 (acc);

  for (; j < m; j++)
    {
      sum += row[j];
    }

  return sum;
}

double
run_kernel (const uint8_t *a, const int32_t *b, int n, int m, weight_fn w)
{
  int_fast64_t bsum = 0;

  for (int j = 0; j < m; j++)
    {
      bsum += b[j];
    }

  int_fast64_t total = bsum * n;

  for (int i = 0; i < n; i++)
    {
      const uint_fast8_t *row = a + (long) i * m;
      total += sum_row (row, m) * w (i);
    }
  return (double) total;
}
