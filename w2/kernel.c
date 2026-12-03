#include "kernel.h"
#include "immintrin.h"
#include <stdint.h>

long
run_kernel (const int32_t *a, long n, int32_t *out)
{
  const __m512i zero = _mm512_setzero_si512 ();

  int_fast64_t i = 0;
  int_fast64_t k = 0;

  for (; n - i >= 64; i += 64)
    {
      __m512i v0 = _mm512_loadu_si512 (a + i);
      __m512i v1 = _mm512_loadu_si512 (a + i + 16);
      __m512i v2 = _mm512_loadu_si512 (a + i + 32);
      __m512i v3 = _mm512_loadu_si512 (a + i + 48);

      __mmask16 m0 = _mm512_cmpgt_epi32_mask (v0, zero);
      __mmask16 m1 = _mm512_cmpgt_epi32_mask (v1, zero);
      __mmask16 m2 = _mm512_cmpgt_epi32_mask (v2, zero);
      __mmask16 m3 = _mm512_cmpgt_epi32_mask (v3, zero);

      unsigned c0 = __builtin_popcount ((unsigned) m0);
      unsigned c1 = __builtin_popcount ((unsigned) m1);
      unsigned c2 = __builtin_popcount ((unsigned) m2);
      unsigned c3 = __builtin_popcount ((unsigned) m3);

      unsigned c01 = c0 + c1;
      unsigned c23 = c2 + c3;

      _mm512_storeu_si512 (out + k, _mm512_maskz_compress_epi32 (m0, v0));
      _mm512_storeu_si512 (out + k + c0,
			   _mm512_maskz_compress_epi32 (m1, v1));
      _mm512_storeu_si512 (out + k + c01,
			   _mm512_maskz_compress_epi32 (m2, v2));
      _mm512_storeu_si512 (out + k + c01 + c2,
			   _mm512_maskz_compress_epi32 (m3, v3));

      k += c01 + c23;
    }

  for (; n - i >= 16; i += 16)
    {
      __m512i v = _mm512_loadu_si512 (a + i);
      __mmask16 mask = _mm512_cmpgt_epi32_mask (v, zero);

      _mm512_storeu_si512 (out + k, _mm512_maskz_compress_epi32 (mask, v));

      k += __builtin_popcount ((unsigned) mask);
    }

  for (; i < n; i++)
    {
      out[k] = a[i];
      k += (a[i] > 0);
    }
  return k;
}
