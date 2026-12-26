#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include <ATen/Context.h>
#include <stdexcept>
#include <unistd.h>

namespace trellis_mlu {
enum class F32Policy { Vector, TensorCore, Gemm, BatchedGemm };

inline void require_generation_thread() {
    if (gettid() != getpid())
        throw std::runtime_error("GGML precision requires the generation main thread");
}

inline F32Policy ampere_f32_policy(const ggml_tensor *result, bool forced_cublas = false) {
    if (!result || result->op != GGML_OP_MUL_MAT || !result->src[0] || !result->src[1]) {
        throw std::runtime_error("unclassified original Ampere FP32 operation");
    }
    const auto *lhs = result->src[0];
    const auto *rhs = result->src[1];
    const auto precision = ggml_get_op_params_i32(result, 0);
    if (result->type != GGML_TYPE_F32 || (precision != GGML_PREC_DEFAULT && precision != GGML_PREC_F32) ||
        ggml_get_op_params_i32(result, 1) != 0 || lhs->ne[0] != rhs->ne[0] ||
        (rhs->type != GGML_TYPE_F32 && rhs->type != GGML_TYPE_F16) ||
        lhs->type != (forced_cublas ? GGML_TYPE_F16 : GGML_TYPE_F32) ||
        (forced_cublas && precision != GGML_PREC_F32)) {
        throw std::runtime_error("unclassified original Ampere FP32 matmul");
    }
    const auto cublas = rhs->ne[2] == 1 && rhs->ne[3] == 1 ? F32Policy::Gemm : F32Policy::BatchedGemm;
    if (forced_cublas)
        return cublas;
    const bool unsafe_view =
        lhs->view_src && lhs->buffer &&
        ggml_backend_buffer_get_usage(lhs->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(lhs) != ggml_backend_buffer_get_alloc_size(lhs->buffer, lhs);
    if (unsafe_view || rhs->type != GGML_TYPE_F32)
        return cublas;
    const auto vector_aligned = [](const ggml_tensor *t) {
        return t->ne[0] % 2 == 0 && t->nb[0] == 4 && t->nb[1] % 8 == 0 && t->nb[2] % 8 == 0 &&
               t->nb[3] % 8 == 0;
    };
    if (rhs->ne[1] <= 3 && vector_aligned(lhs))
        return F32Policy::Vector;
    if (lhs->ne[1] == 1 && rhs->ne[1] > 8 && result->ne[2] == 1 && result->ne[3] == 1 &&
        ggml_is_contiguous(lhs) && ggml_is_contiguous(rhs) && ggml_is_contiguous(result) &&
        vector_aligned(rhs)) {
        return F32Policy::Vector;
    }
    if (rhs->ne[1] <= 16 && lhs->ne[0] % 32 == 0 && lhs->ne[1] % 32 == 0 && vector_aligned(lhs)) {
        return F32Policy::TensorCore;
    }
    return cublas;
}

inline bool allows_tf32(F32Policy policy) {
    return policy == F32Policy::TensorCore || policy == F32Policy::Gemm;
}

class ScopedTF32 {
  public:
    explicit ScopedTF32(F32Policy policy) : enabled_(allows_tf32(policy)) {
        require_generation_thread();
        if (at::globalContext().allowTF32CuBLAS() || at::NoTF32Guard::should_disable_tf32()) {
            throw std::runtime_error("unexpected default or enclosing TF32 guard at GGML matmul");
        }
        if (enabled_)
            at::globalContext().setAllowTF32CuBLAS(true);
    }
    ~ScopedTF32() {
        if (enabled_)
            at::globalContext().setAllowTF32CuBLAS(false);
    }
    ScopedTF32(const ScopedTF32 &) = delete;
    ScopedTF32 &operator=(const ScopedTF32 &) = delete;

  private:
    bool enabled_;
};
} // namespace trellis_mlu
