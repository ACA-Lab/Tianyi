#pragma once

#include "ggml.h"
#include <cstdint>

enum ggml_mlu_support_reason {
    GGML_MLU_SUPPORTED_METADATA = 1,
    GGML_MLU_SUPPORTED_QUANT_MATMUL,
    GGML_MLU_SUPPORTED_F16_ATTENTION,
    GGML_MLU_SUPPORTED_COPY_CONTRACT,
    GGML_MLU_UNSUPPORTED_OP,
    GGML_MLU_UNSUPPORTED_TYPE,
    GGML_MLU_UNSUPPORTED_SHAPE,
};

static inline bool ggml_mlu_contiguous(const ggml_tensor *t) {
    if (!t)
        return false;
    int block = 1;
    size_t type_size = 0;
    switch (t->type) {
    case GGML_TYPE_F32:
        type_size = 4;
        break;
    case GGML_TYPE_F16:
        type_size = 2;
        break;
    case GGML_TYPE_Q4_K:
        type_size = 144;
        block = 256;
        break;
    case GGML_TYPE_Q6_K:
        type_size = 210;
        block = 256;
        break;
    default:
        return false;
    }
    if (t->ne[0] % block != 0 || t->nb[0] != type_size)
        return false;
    const size_t row = (size_t)(t->ne[0] / block) * type_size;
    if (t->nb[1] != row)
        return false;
    if (t->ne[2] > 1 && t->nb[2] != row * (size_t)t->ne[1])
        return false;
    if (t->ne[3] > 1 && t->nb[3] != t->nb[2] * (size_t)t->ne[2])
        return false;
    return true;
}

static inline bool ggml_mlu_copy_contract(const ggml_tensor *op) {
    if (!op || !op->src[0])
        return false;
    const ggml_tensor *a = op->src[0];
    if (a->type != GGML_TYPE_F32 || !((op->op == GGML_OP_CPY && op->type == GGML_TYPE_F16) ||
                                      (op->op == GGML_OP_CONT && op->type == GGML_TYPE_F32)))
        return false;

    // The copy kernel maps logical elements through each tensor's own strides.
    // Runtime KV copies are also produced for warm-up and single-token decode.
    uint64_t source_count = 1, dest_count = 1;
    for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
        if (a->ne[dim] <= 0 || a->ne[dim] > INT32_MAX || op->ne[dim] <= 0 ||
            op->ne[dim] > INT32_MAX || !a->nb[dim] || !op->nb[dim])
            return false;
        if (source_count > INT64_MAX / (uint64_t)a->ne[dim] ||
            dest_count > INT64_MAX / (uint64_t)op->ne[dim])
            return false;
        source_count *= (uint64_t)a->ne[dim];
        dest_count *= (uint64_t)op->ne[dim];
    }
    return source_count == dest_count;
}

static inline ggml_mlu_support_reason ggml_mlu_support_reason_for(const ggml_tensor *op) {
    if (!op)
        return GGML_MLU_UNSUPPORTED_OP;
    if (op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE ||
        op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {
        return GGML_MLU_SUPPORTED_METADATA;
    }
    if (op->op == GGML_OP_CPY || op->op == GGML_OP_CONT) {
        return ggml_mlu_copy_contract(op) ? GGML_MLU_SUPPORTED_COPY_CONTRACT
                                          : GGML_MLU_UNSUPPORTED_SHAPE;
    }
    if (op->op != GGML_OP_MUL_MAT)
        return GGML_MLU_UNSUPPORTED_OP;
    const ggml_tensor *a = op->src[0], *b = op->src[1];
    if (!a || !b || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || b->ne[1] <= 0) {
        return GGML_MLU_UNSUPPORTED_TYPE;
    }
    if (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q6_K) {
        const bool ok = ggml_mlu_contiguous(a) && ggml_mlu_contiguous(b) &&
                        ggml_mlu_contiguous(op) && a->ne[0] % 256 == 0 && a->ne[1] % 128 == 0 &&
                        b->ne[2] == 1 && b->ne[3] == 1 && op->ne[2] == 1 && op->ne[3] == 1;
        return ok ? GGML_MLU_SUPPORTED_QUANT_MATMUL : GGML_MLU_UNSUPPORTED_SHAPE;
    }
    if (a->type == GGML_TYPE_F16) {
        const bool ok = a->nb[0] == sizeof(uint16_t) && b->nb[0] == sizeof(float) &&
                        op->nb[0] == sizeof(float) && op->ne[0] == a->ne[1] &&
                        op->ne[1] == b->ne[1] && a->ne[0] == b->ne[0] &&
                        (a->ne[2] == b->ne[2] || b->ne[2] % a->ne[2] == 0) &&
                        (a->ne[3] == b->ne[3] || b->ne[3] % a->ne[3] == 0);
        return ok ? GGML_MLU_SUPPORTED_F16_ATTENTION : GGML_MLU_UNSUPPORTED_SHAPE;
    }
    return GGML_MLU_UNSUPPORTED_TYPE;
}
