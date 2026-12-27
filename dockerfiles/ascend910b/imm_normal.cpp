#include <cmath>
#include <pybind11/numpy.h>
#include "ptx/minimal.hpp"

// Reduce u to 2^n * (1 + y), then evaluate the FP32 log1p polynomial
// with the same rounding between operations as the IMM noise generator.
static float log_uniform(float u) {
    using namespace mufu_model;
    const uint32_t bits = fp32_bits(u);
    const int exponent = (static_cast<int>(bits) - 0x3f2aaaab) >> 23;
    const float y = fp32_value(bits - exponent * (1 << 23)) - 1.f;
    float p = -0.130188569f;
    for (float c : {0.140846103f, -0.121486276f, 0.139806107f, -0.166842356f,
                    0.200122997f, -0.249996692f, 0.333331823f, -0.5f}) {
        p = std::fma(p, y, c);
    }
    return std::fma(static_cast<float>(exponent), 0.69314718f, std::fma(p * y, y, y));
}

template<mufu_model::minimal::Path op>
static float normal(float x, float y) {
    using namespace mufu_model;
    constexpr float turn = 0x1p-32f * 6.2831855f;
    const float angle = std::fma(y, turn, 0.5f * turn);
    const float value = fp32_value(minimal::f32(op, fp32_bits(angle)));
    return std::sqrt(-2.f * log_uniform(x * 0x1p-32f + 0x1p-33f)) * value;
}

PYBIND11_MODULE(_imm_normal, module) {
    using mufu_model::minimal::Path;
    module.def("normal", pybind11::vectorize(normal<Path::SIN>));
    module.def("normal_cos", pybind11::vectorize(normal<Path::COS>));
}
