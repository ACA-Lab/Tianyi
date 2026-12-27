// UV atlas triangles have z=0,w=1. Coverage uses pixel centers, with
// top-left edge ownership and the upstream last-nonempty-chunk rule.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct Point {
    double x, y;
};
double edge(Point a, Point b, Point p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }
bool covered(double e, Point a, Point b) {
    return e > 0 || (e == 0 && (a.y > b.y || (a.y == b.y && a.x < b.x)));
}
extern "C" void raster(int n, int size, const float *uv, const float *v, const int32_t *f, int32_t *id,
                       float *xyz) {
    for (int i = 0; i < n; i++) {
        int a = f[3 * i], b = f[3 * i + 1], c = f[3 * i + 2];
        auto point = [&](int k) {
            return Point{(uv[2 * k] * 2.f - 1.f + 1.f) * size * .5,
                         (uv[2 * k + 1] * 2.f - 1.f + 1.f) * size * .5};
        };
        Point p = point(a), q = point(b), r = point(c);
        double area = edge(p, q, r);
        if (area == 0)
            continue;
        if (area < 0) {
            std::swap(b, c);
            std::swap(q, r);
            area = -area;
        }
        int x0 = std::max(0, int(std::ceil(std::min({p.x, q.x, r.x}) - .5)));
        int y0 = std::max(0, int(std::ceil(std::min({p.y, q.y, r.y}) - .5)));
        int x1 = std::min(size - 1, int(std::floor(std::max({p.x, q.x, r.x}) - .5)));
        int y1 = std::min(size - 1, int(std::floor(std::max({p.y, q.y, r.y}) - .5)));
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                Point t{x + .5, y + .5};
                double l0 = edge(q, r, t), l1 = edge(r, p, t), l2 = edge(p, q, t);
                if (!covered(l0, q, r) || !covered(l1, r, p) || !covered(l2, p, q))
                    continue;
                int k = y * size + x;
                id[k] = i + 1;
                float pa = l0 / area, pb = l1 / area, pc = 1.f - pa - pb;
                for (int d = 0; d < 3; d++)
                    xyz[3 * k + d] = pa * v[a * 3 + d] + pb * v[b * 3 + d] + pc * v[c * 3 + d];
            }
    }
}
