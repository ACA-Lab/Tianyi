#include <math.h>
#include <stdint.h>

// Interpolate the mesh position at each covered UV texel center.
void raster(int height, int width, int count, const float *uv, const int32_t *uv_faces,
            const float *vertices, const int64_t *faces, float *xyz, uint8_t *mask) {
    for (int face = 0; face < count; ++face) {
        float x[3], y[3];
        for (int i = 0; i < 3; ++i) {
            int index = uv_faces[3 * face + i] * 2;
            x[i] = uv[index] * width - 0.5f;
            y[i] = uv[index + 1] * height - 0.5f;
        }
        float area = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]);
        if (fabsf(area) < 1e-12f)
            continue;

        int top = fmax(0, ceil(fmin(y[0], fmin(y[1], y[2]))));
        int bottom = fmin(height - 1, floor(fmax(y[0], fmax(y[1], y[2]))));
        int left = fmax(0, ceil(fmin(x[0], fmin(x[1], x[2]))));
        int right = fmin(width - 1, floor(fmax(x[0], fmax(x[1], x[2]))));
        const int64_t *triangle = faces + 3 * face;
        for (int row = top; row <= bottom; ++row) {
            for (int col = left; col <= right; ++col) {
                float dx = col - x[2], dy = row - y[2];
                float a = ((y[1] - y[2]) * dx + (x[2] - x[1]) * dy) / area;
                float b = ((y[2] - y[0]) * dx + (x[0] - x[2]) * dy) / area;
                if (a < 0 || b < 0 || a + b > 1.0f)
                    continue;
                int pixel = row * width + col;
                mask[pixel] = 1;
                for (int k = 0; k < 3; ++k) {
                    xyz[3 * pixel + k] = a * vertices[3 * triangle[0] + k]
                                       + b * vertices[3 * triangle[1] + k]
                                       + (1 - a - b) * vertices[3 * triangle[2] + k];
                }
            }
        }
    }
}
