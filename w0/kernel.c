#include "kernel.h"

/* 上一届的同学交上来的版本：手动展开 4 路"让它更快"。
 * 本地随手试了几个数没问题，交上去却判错了。 */
int64_t
run_kernel (const int32_t *a, int n)
{
  int64_t sum = 0;
  int i = 0;

  for (; i + 3 < n; i += 4)
    {
      sum +=
	(int64_t) a[i] * a[i] +
	(int64_t) a[i + 1] * a[i + 1] +
	(int64_t) a[i + 2] * a[i + 2] + (int64_t) a[i + 3] * a[i + 3];
    }

  for (; i < n; i++)
    {
      sum += (int64_t) a[i] * a[i];
    }

  return sum;
}
