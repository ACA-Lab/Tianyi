#include "ggml-mlu.h"
#include "ggml-mlu-policy.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <cnrt.h>

extern "C" int ggml_mlu_q4k_matmul_dev(const void *, const float *, float *, int, int, int, int);
extern "C" int ggml_mlu_q6k_matmul_dev(const void *, const float *, float *, int, int, int, int);
extern "C" int ggml_mlu_f16_matmul_dev(const void *, const float *, float *, int, int, int,
                                       uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern "C" int ggml_mlu_copy_dev(const void *, void *, int, int, int, int, int, int, int, int, int,
                                 int, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                 uint64_t, uint64_t);

static const size_t MLU_ALIGN = 64;

struct mlu_buffer_context {
    void *ptr = nullptr;
    size_t size = 0;
    mlu_buffer_context(void *p, size_t n) : ptr(p), size(n) {}
};

struct mlu_backend_context {
    int device = 0;
    explicit mlu_backend_context(int d) : device(d) {}
};

struct mlu_device_context {
    int device = 0;
    explicit mlu_device_context(int d = 0) : device(d) {}
};

static void mlu_set_device(int device) { cnrtSetDevice(device); }

static void mlu_buffer_free(ggml_backend_buffer_t buffer) {
    auto *ctx = (mlu_buffer_context *)buffer->context;
    if (ctx->ptr) {
        cnrtFree(ctx->ptr);
    }
    delete ctx;
}

static void *mlu_buffer_base(ggml_backend_buffer_t buffer) {
    return ((mlu_buffer_context *)buffer->context)->ptr;
}

static void mlu_buffer_set(ggml_backend_buffer_t, ggml_tensor *tensor, const void *data,
                           size_t offset, size_t size) {
    if (cnrtMemcpy((char *)tensor->data + offset, const_cast<void *>(data), size,
                   cnrtMemcpyHostToDev) != cnrtSuccess)
        GGML_ABORT("MLU tensor set failed for %s", tensor->name);
}

static void mlu_buffer_get(ggml_backend_buffer_t, const ggml_tensor *tensor, void *data,
                           size_t offset, size_t size) {
    if (cnrtMemcpy(data, (char *)tensor->data + offset, size, cnrtMemcpyDevToHost) != cnrtSuccess)
        GGML_ABORT("MLU tensor get failed for %s", tensor->name);
}

static void mlu_buffer_memset(ggml_backend_buffer_t, ggml_tensor *tensor, uint8_t value,
                              size_t offset, size_t size) {
    if (cnrtMemset((char *)tensor->data + offset, value, size) != cnrtSuccess)
        GGML_ABORT("MLU tensor memset failed for %s", tensor->name);
}

static bool mlu_buffer_cpy(ggml_backend_buffer_t, const ggml_tensor *src, ggml_tensor *dst) {
    if (src->data == nullptr || dst->data == nullptr)
        return false;
    const size_t size = ggml_nbytes(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        return cnrtMemcpy(dst->data, src->data, size, cnrtMemcpyHostToDev) == cnrtSuccess;
    }
    return cnrtMemcpy(dst->data, src->data, size, cnrtMemcpyDevToDev) == cnrtSuccess;
}

static void mlu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto *ctx = (mlu_buffer_context *)buffer->context;
    if (cnrtMemset(ctx->ptr, value, ctx->size) != cnrtSuccess)
        GGML_ABORT("MLU buffer clear failed");
}

static const ggml_backend_buffer_i mlu_buffer_i = {
    /* .free_buffer   = */ mlu_buffer_free,
    /* .get_base      = */ mlu_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ mlu_buffer_memset,
    /* .set_tensor    = */ mlu_buffer_set,
    /* .get_tensor    = */ mlu_buffer_get,
    /* .cpy_tensor    = */ mlu_buffer_cpy,
    /* .clear         = */ mlu_buffer_clear,
    /* .reset         = */ nullptr,
};

static ggml_backend_buffer_t mlu_buffer_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto *dev = (mlu_device_context *)buft->device->context;
    mlu_set_device(dev->device);
    void *ptr = nullptr;
    size = size ? size : 1;
    if (cnrtMalloc(&ptr, size) != cnrtSuccess)
        return nullptr;
    if (!ptr)
        return nullptr;
    auto *ctx = new mlu_buffer_context{ptr, size};
    return ggml_backend_buffer_init(buft, mlu_buffer_i, ctx, size);
}

static size_t mlu_buffer_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor *t) {
    return ggml_nbytes(t);
}

static const char *mlu_buft_name(ggml_backend_buffer_type_t) { return "MLU0"; }
static size_t mlu_buft_alignment(ggml_backend_buffer_type_t) { return MLU_ALIGN; }
static bool mlu_buft_is_host(ggml_backend_buffer_type_t) { return false; }

static const ggml_backend_buffer_type_i mlu_buft_i = {
    mlu_buft_name, mlu_buffer_alloc,      mlu_buft_alignment,
    nullptr,       mlu_buffer_alloc_size, mlu_buft_is_host,
};

static ggml_backend_buffer_type_t mlu_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ mlu_buft_i,
        /* .device = */ nullptr,
        /* .context = */ nullptr,
    };
    return &buft;
}

static const char *mlu_backend_name(ggml_backend_t) { return "MLU"; }
static void mlu_backend_free(ggml_backend_t backend) {
    delete (mlu_backend_context *)backend->context;
    delete backend;
}

static enum ggml_status mlu_graph_compute(ggml_backend_t backend, ggml_cgraph *graph) {
    auto *ctx = (mlu_backend_context *)backend->context;
    mlu_set_device(ctx->device);
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor *node = graph->nodes[i];
        int rc = 0;
        switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            break;
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            const ggml_tensor *a = node->src[0];
            if (!ggml_mlu_copy_contract(node)) {
                rc = -4;
                break;
            }
            const int src_kind = a->type == GGML_TYPE_F16 ? 1 : 0;
            const int dst_kind = node->type == GGML_TYPE_F16 ? 1 : 0;
            rc = ggml_mlu_copy_dev(a->data, node->data, src_kind, dst_kind, (int)a->ne[0],
                                   (int)a->ne[1], (int)a->ne[2], (int)a->ne[3], (int)node->ne[0],
                                   (int)node->ne[1], (int)node->ne[2], (int)node->ne[3], a->nb[0],
                                   a->nb[1], a->nb[2], a->nb[3], node->nb[0], node->nb[1],
                                   node->nb[2], node->nb[3]);
        } break;
        case GGML_OP_MUL_MAT: {
            const ggml_tensor *a = node->src[0];
            const ggml_tensor *b = node->src[1];
            const int rows = (int)a->ne[1];
            const int k = (int)a->ne[0];
            const int ncols = (int)b->ne[1];
            if (a->type == GGML_TYPE_Q4_K)
                rc = ggml_mlu_q4k_matmul_dev(a->data, (const float *)b->data, (float *)node->data,
                                             rows, k, ncols, (int)(node->nb[1] / sizeof(float)));
            else if (a->type == GGML_TYPE_Q6_K)
                rc = ggml_mlu_q6k_matmul_dev(a->data, (const float *)b->data, (float *)node->data,
                                             rows, k, ncols, (int)(node->nb[1] / sizeof(float)));
            else if (a->type == GGML_TYPE_F16) {
                const int64_t ne02 = a->ne[2], ne03 = a->ne[3];
                const int64_t ne12 = b->ne[2], ne13 = b->ne[3];
                const int64_t r2 = ne12 / ne02, r3 = ne13 / ne03;
                for (int64_t i13 = 0; i13 < ne13 && rc == 0; ++i13) {
                    for (int64_t i12 = 0; i12 < ne12 && rc == 0; ++i12) {
                        const int64_t i02 = i12 / r2, i03 = i13 / r3;
                        const uint8_t *ap =
                            (const uint8_t *)a->data + i02 * a->nb[2] + i03 * a->nb[3];
                        const float *bp = (const float *)((const uint8_t *)b->data +
                                                          i12 * b->nb[2] + i13 * b->nb[3]);
                        float *cp = (float *)((uint8_t *)node->data + i12 * node->nb[2] +
                                              i13 * node->nb[3]);
                        rc = ggml_mlu_f16_matmul_dev(ap, bp, cp, (int)a->ne[1], (int)a->ne[0],
                                                     (int)b->ne[1], a->nb[0], a->nb[1], b->nb[0],
                                                     b->nb[1], node->nb[0], node->nb[1]);
                    }
                }
            } else
                rc = -2;
        } break;
        default:
            rc = -3;
        }
        if (rc != 0) {
            GGML_LOG_ERROR("MLU graph op %s node %s failed: %d\n", ggml_op_name(node->op),
                           node->name, rc);
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i mlu_backend_i = {
    mlu_backend_name, mlu_backend_free, nullptr, nullptr,           nullptr, nullptr, nullptr,
    nullptr,          nullptr,          nullptr, mlu_graph_compute, nullptr, nullptr,
};

static ggml_guid_t mlu_guid() {
    static ggml_guid guid = {0x6d, 0x31, 0x39, 0x35, 0x4d, 0x4c, 0x55, 0x30,
                             0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};
    return &guid;
}

ggml_backend_t ggml_backend_mlu_init(void) {
    auto *ctx = new mlu_backend_context{0};
    return new ggml_backend{mlu_guid(), mlu_backend_i,
                            ggml_backend_reg_dev_get(ggml_backend_mlu_reg(), 0), ctx};
}

bool ggml_backend_is_mlu(ggml_backend_t backend) {
    return backend && ggml_guid_matches(backend->guid, mlu_guid());
}

static const char *dev_name(ggml_backend_dev_t) { return "MLU0"; }
static const char *dev_desc(ggml_backend_dev_t) { return "Cambricon MLU logical device 0"; }
static void dev_memory(ggml_backend_dev_t, size_t *f, size_t *t) { cnrtMemGetInfo(f, t); }
static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}
static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props *p) {
    p->name = dev_name(dev);
    p->description = dev_desc(dev);
    dev_memory(dev, &p->memory_free, &p->memory_total);
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    p->caps = {false, false, false, false};
}
static ggml_backend_t dev_init(ggml_backend_dev_t, const char *) { return ggml_backend_mlu_init(); }
static ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t b = mlu_buffer_type();
    b->device = dev;
    return b;
}
static bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor *op) {
    const auto reason = ggml_mlu_support_reason_for(op);
    return reason != GGML_MLU_UNSUPPORTED_OP && reason != GGML_MLU_UNSUPPORTED_TYPE &&
           reason != GGML_MLU_UNSUPPORTED_SHAPE;
}
static bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t bt) {
    return bt == mlu_buffer_type();
}
static bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor *op) {
    return op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_CPY || op->op == GGML_OP_CONT;
}

static const ggml_backend_device_i mlu_device_i = {
    dev_name,          dev_desc,       dev_memory, dev_type, dev_props,
    dev_init,          dev_buft,       nullptr,    nullptr,  dev_supports_op,
    dev_supports_buft, dev_offload_op, nullptr,    nullptr,  nullptr,
};

static const char *reg_name(ggml_backend_reg_t) { return "MLU"; }
static size_t reg_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t reg_dev(ggml_backend_reg_t reg, size_t index) {
    static mlu_device_context ctx{0};
    static ggml_backend_device dev{mlu_device_i, reg, &ctx};
    return index == 0 ? &dev : nullptr;
}
static void *reg_proc(ggml_backend_reg_t, const char *) { return nullptr; }
static const ggml_backend_reg_i mlu_reg_i = {reg_name, reg_count, reg_dev, reg_proc};

ggml_backend_reg_t ggml_backend_mlu_reg(void) {
    static ggml_backend_reg reg{mlu_reg_i, nullptr};
    return &reg;
}
