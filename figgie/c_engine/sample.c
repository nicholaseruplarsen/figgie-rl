#include <stdint.h>
#include <stddef.h>
#include <math.h>

// Row-major unnormalized policy weights, one independent uniform draw per row.
// Return the first invalid row, or rows on success. No allocation or global RNG.
size_t sample_masked(size_t rows, size_t width, const float *weights,
                     const uint8_t *mask, const double *draws, int32_t *actions) {
    for (size_t i = 0; i < rows; ++i, weights += width, mask += width) {
        double total = 0;
        int32_t last = -1;
        for (size_t j = 0; j < width; ++j) {
            if (!mask[j]) continue;
            if (!isfinite(weights[j]) || weights[j] < 0) return i;
            total += weights[j];
            if (weights[j] > 0) last = (int32_t)j;
        }
        if (last < 0 || !(draws[i] >= 0 && draws[i] < 1)) return i;
        double target = draws[i] * total, cumulative = 0;
        actions[i] = last; // Handle a target rounded up to total.
        for (size_t j = 0; j < width; ++j) {
            if (mask[j]) cumulative += weights[j];
            if (cumulative > target) {
                actions[i] = (int32_t)j;
                break;
            }
        }
    }
    return rows;
}
