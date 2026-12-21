// Compile with FP contraction disabled to preserve FP32 depth comparisons.
// Specialize only fully in-viewport triangles to exact integer bounding boxes.
// Non-quantized triangles retain the complete tile predicate including mixed w.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
using std::max;
using std::min;
extern "C" void raster(int H, int W, int n, const float* corners, const int32_t* grid,
                       const uint8_t* ok, const uint8_t* quant, const uint8_t* positive,
                       const float* lo, const float* hi, int32_t* ids) {
  std::vector<float> near(H * W, std::numeric_limits<float>::infinity());
  std::fill(ids, ids + H * W, -1);
  for (int f = 0; f < n; f++) {
    if (!ok[f]) continue;
    auto v = corners + 12 * f;
    auto g = grid + 6 * f;
    int x0 = 0, x1 = W - 1, y0 = 0, y1 = H - 1;
    float dz[3] = {};
    if (quant[f]) {
      x0 = (min({g[0], g[2], g[4]}) + 7) / 16;
      y0 = (min({g[1], g[3], g[5]}) + 7) / 16;
      x1 = min(W - 1, (max({g[0], g[2], g[4]}) - 8) / 16);
      y1 = min(H - 1, (max({g[1], g[3], g[5]}) - 8) / 16);
      for (int k = 0; k < 3; k++) dz[k] = v[4 * k + 2] / v[4 * k + 3];
    } else if (positive[f]) {
      // Discard whole empty tiles first. Mixed-w triangles never take this path.
      while (x0 < W && lo[2 * f] > min(W, x0 + 32) - .5f) x0 += 32;
      while (y0 < H && lo[2 * f + 1] > min(H, y0 + 32) - .5f) y0 += 32;
      while (x1 >= 0 && hi[2 * f] < x1 / 32 * 32 + .5f) x1 = x1 / 32 * 32 - 1;
      while (y1 >= 0 && hi[2 * f + 1] < y1 / 32 * 32 + .5f) y1 = y1 / 32 * 32 - 1;
    }
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float z = 0;
        if (quant[f]) {
          int a[3], u[3], t[3];
          for (int k = 0; k < 3; k++) {
            u[k] = g[2 * k] - 16 * x - 8;
            t[k] = g[2 * k + 1] - 16 * y - 8;
          }
          for (int k = 0; k < 3; k++) {
            int r = (k + 1) % 3, l = (k + 2) % 3;
            a[k] = u[r] * t[l] - t[r] * u[l];
          }
          int s = a[0] + a[1] + a[2], sign = s >= 0 ? 1 : -1;
          if (!s) continue;
          bool inside = true;
          for (int k = 0; k < 3; k++) {
            if (a[k] * sign < 0) {
              inside = false;
              break;
            }
            if (!a[k]) {
              int r = (k + 1) % 3, l = (k + 2) % 3;
              int dx = (u[l] - u[r]) * sign, dy = (t[l] - t[r]) * sign;
              if (!(dy < 0 || (dy == 0 && dx > 0))) {
                inside = false;
                break;
              }
            }
          }
          if (!inside) continue;
          for (int k = 0; k < 3; k++) z += (float(a[k]) / float(s)) * dz[k];
        } else if (positive[f]) {
          int bx = x / 32 * 32, by = y / 32 * 32;
          if (!(lo[2 * f] <= min(W, bx + 32) - .5f && hi[2 * f] >= bx + .5f &&
                lo[2 * f + 1] <= min(H, by + 32) - .5f && hi[2 * f + 1] >= by + .5f))
            continue;
        }
        float sx = (x + .5f) * (2.f / W) - 1.f, sy = (y + .5f) * (2.f / H) - 1.f;
        float qx[3], qy[3], a[3], w = 0, t = 0;
        for (int k = 0; k < 3; k++) {
          qx[k] = v[4 * k] - v[4 * k + 3] * sx;
          qy[k] = v[4 * k + 1] - v[4 * k + 3] * sy;
        }
        for (int k = 0; k < 3; k++) {
          int r = (k + 1) % 3, l = (k + 2) % 3;
          a[k] = qx[r] * qy[l] - qy[r] * qx[l];
          w += a[k] * v[4 * k + 3];
          t += a[k];
        }
        if (!((w > 0 && t > 0) || (w < 0 && t < 0))) continue;
        if (!quant[f]) {
          if (!((a[0] >= 0 && a[1] >= 0 && a[2] >= 0) || (a[0] <= 0 && a[1] <= 0 && a[2] <= 0)))
            continue;
          z = (a[0] * v[2] + a[1] * v[6] + a[2] * v[10]) / w;
        }
        // Faces are visited in ascending order so equal depths select the larger ID.
        auto i = y * W + x;
        if (z >= -1 && z <= 1 && z <= near[i]) {
          near[i] = z;
          ids[i] = f;
        }
      }
  }
}
