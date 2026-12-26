#include <algorithm>
#include <cmath>
#include <cstdint>

using U32 = uint32_t;
using U64 = uint64_t;
using S32 = int32_t;
using S64 = int64_t;

static void add_add_carry(U32& rlo, U32 alo, U32 blo, U32& rhi, U32 ahi, U32 bhi) {
    U64 r = (U64(ahi) << 32 | alo) + (U64(bhi) << 32 | blo);
    rlo = U32(r);
    rhi = U32(r >> 32);
}

static U32 sat_add_clamp11(S32 a, U32 b) {
    S64 value = S64(a) + S64(b);
    return U32(std::min<S64>(std::max<S64>(value, 0), 11));
}

static S64 to_s64_float(float value) { return static_cast<S64>(std::nearbyint(value)); }

static U32 to_u32_sat_float(float value) {
    double rounded = std::nearbyint(value);
    if (rounded <= 0.0) return 0;
    if (rounded >= 4294967295.0) return 0xffffffffu;
    return U32(rounded);
}

extern "C" U32 m002044_cover8x8_select_flips(S32 dx, S32 dy) {
    U32 flips = 0;
    if (dy > 0 || (dy == 0 && dx <= 0)) flips ^= 8 ^ 4 ^ 32;
    if (dx > 0) flips ^= 8 ^ 4;
    if (std::abs(dx) < std::abs(dy)) flips ^= 16 ^ 4;
    return flips;
}

static U64 lookup_mask(S64 yinit, U32 yinc, U32 flips, const U64* lut) {
    U64 u = U64(yinit);
    U32 yfrac = U32(u);
    S32 high = S32(U32(u >> 32));
    U32 shape = U32(std::min(std::max(high + 4, 0), 11));
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    U32 oct = flips & 24;
    U64 mask = lut[oct / 8 + shape * 4];
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    shape = sat_add_clamp11(high + 4, U32(__builtin_popcount(shape & 15)));
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    add_add_carry(yfrac, yfrac, yinc, shape, shape, shape);
    mask |= lut[384 + oct / 8 + shape * 4];
    return flips >= 32 ? ~mask : mask;
}

extern "C" U64 m002044_cover8x8_exact_fast(
    const U64* lut, S32 ox, S32 oy, S32 dx, S32 dy
) {
    U32 flips = m002044_cover8x8_select_flips(dx, dy);
    S32 t = ox * dy - oy * dx;
    float det = float((flips & 8) ? t - dy * (7 << 4) : t);
    if (flips >= 32) det = -det;
    float denominator = float(std::abs((flips & 16) ? dy : dx));
    float xrcp = 1.0f / denominator;
    float yzero = det * float(1 << 28) * xrcp + float(1 << 12);
    S64 yinit = to_s64_float((flips & 4) ? -yzero : yzero);
    float numerator = float(std::abs((flips & 16) ? dx : dy));
    U32 yinc = to_u32_sat_float(numerator * xrcp * 65536.0f * 65536.0f);
    return lookup_mask(yinit, yinc, flips, lut);
}
