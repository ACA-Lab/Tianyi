#include <math.h>
#include <stddef.h>
#include <stdint.h>

void philox_normal(const uint64_t *x, const uint64_t *y, float *values, size_t count)
{
    const float inv = 0x1p-32f;
    const float turn = inv * 6.2831855f;
    for (size_t i = 0; i < count; ++i) {
        float u = fmaf((float)x[i], inv, inv / 2.0f);
        float angle = fmaf((float)y[i], turn, turn / 2.0f);
        values[i] = sqrtf(-2.0f * logf(u)) * sinf(angle);
    }
}
