// MLU backend for the TRELLIS.2 Q4 graph.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include <ATen/ATen.h>
#include <cnrt.h>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include "ampere_f32_policy.h"

void trellis_mlu_mul_mat_q4_0(ggml_tensor *result, bool mmq);
void trellis_mlu_copy_q4_0_f32(ggml_tensor *result);
void trellis_mlu_mul_mat_f16(const at::Tensor &input, const at::Tensor &weight, at::Tensor &output,
                             bool accumulate_f32);
void trellis_mlu_mul_mat_vec_f16(const at::Tensor &matrix, const at::Tensor &vector, at::Tensor &output);
void trellis_mlu_flash_attention(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
                                 const at::Tensor &mask, at::Tensor &output, float scale);

static void check(cnrtRet_t r) {
    if (r != cnrtSuccess)
        throw std::runtime_error("CNRT failed");
}
static ggml_backend_device dev{};
static ggml_backend_buffer_type buft{};
static const char *name(ggml_backend_t) { return "MLU0"; }
static const char *bufname(ggml_backend_buffer_type_t) { return "MLU0"; }
static size_t align(ggml_backend_buffer_type_t) { return 256; }
static void *base(ggml_backend_buffer_t b) { return b->context; }
static void free_buf(ggml_backend_buffer_t b) {
    if (b->context)
        cnrtFree(b->context);
}
static void set(ggml_backend_buffer_t, ggml_tensor *t, const void *p, size_t off, size_t n) {
    check(cnrtMemcpy((char *)t->data + off, (void *)p, n, cnrtMemcpyHostToDev));
}
static void get(ggml_backend_buffer_t, const ggml_tensor *t, void *p, size_t off, size_t n) {
    check(cnrtSyncDevice());
    check(cnrtMemcpy(p, (char *)t->data + off, n, cnrtMemcpyDevToHost));
}
static void clear(ggml_backend_buffer_t b, uint8_t value) { check(cnrtMemset(b->context, value, b->size)); }
static ggml_backend_buffer_t alloc(ggml_backend_buffer_type_t t, size_t n) {
    void *p = nullptr;
    check(cnrtMalloc(&p, n ? n : 256));
    ggml_backend_buffer_i i{};
    i.free_buffer = free_buf;
    i.get_base = base;
    i.set_tensor = set;
    i.get_tensor = get;
    i.clear = clear;
    return ggml_backend_buffer_init(t, i, p, n);
}
static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return &buft; }
static at::Tensor view(ggml_tensor *t) {
    if (!t || !t->data)
        throw std::runtime_error("missing tensor data");
    at::ScalarType dtype;
    size_t size;
    switch (t->type) {
    case GGML_TYPE_F32:
        dtype = at::kFloat;
        size = 4;
        break;
    case GGML_TYPE_F16:
        dtype = at::kHalf;
        size = 2;
        break;
    case GGML_TYPE_BF16:
        dtype = at::kBFloat16;
        size = 2;
        break;
    case GGML_TYPE_I32:
        dtype = at::kInt;
        size = 4;
        break;
    default:
        throw std::runtime_error("unsupported tensor dtype");
    }
    for (int i = 0; i < 4; i++)
        if (t->nb[i] % size)
            throw std::runtime_error("unaligned tensor stride");
    auto o = at::TensorOptions().dtype(dtype).device(c10::Device(c10::DeviceType::PrivateUse1, 0));
    return at::from_blob(t->data, {t->ne[3], t->ne[2], t->ne[1], t->ne[0]},
                         {int64_t(t->nb[3] / size), int64_t(t->nb[2] / size), int64_t(t->nb[1] / size),
                          int64_t(t->nb[0] / size)},
                         o);
}
static at::Tensor repeat_to(at::Tensor x, at::Tensor target) {
    std::vector<int64_t> n(4);
    for (int i = 0; i < 4; i++) {
        if (target.size(i) % x.size(i))
            throw std::runtime_error("invalid repeat broadcast");
        n[i] = target.size(i) / x.size(i);
    }
    return x.repeat(n);
}

enum class HalfMatmul { F32Cublas, F16Cublas, Mmvf, Mmf };

static HalfMatmul ampere_half_matmul(const ggml_tensor *result) {
    const auto *left = result->src[0];
    const auto *right = result->src[1];
    constexpr size_t half_size = sizeof(uint16_t);
    const bool unsafe_compute_view =
        left->view_src && left->buffer &&
        ggml_backend_buffer_get_usage(left->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(left) != ggml_backend_buffer_get_alloc_size(left->buffer, left);
    const bool packed_half_stride = left->nb[0] == half_size && left->nb[1] % (2 * half_size) == 0 &&
                                    left->nb[2] % (2 * half_size) == 0 && left->nb[3] % (2 * half_size) == 0;
    if (!unsafe_compute_view && right->type == GGML_TYPE_F32 && packed_half_stride) {
        const bool small_left = left->ne[1] <= 512 || left->ne[2] * left->ne[3] == 1;
        if (right->ne[1] == 1 && left->ne[0] % 2 == 0 && small_left) {
            return HalfMatmul::Mmvf;
        }
        if (right->ne[1] <= 16 && left->ne[0] % 64 == 0 && left->ne[1] % 32 == 0) {
            return HalfMatmul::Mmf;
        }
    }
    return result->op_params[0] == GGML_PREC_F32 ? HalfMatmul::F32Cublas : HalfMatmul::F16Cublas;
}

static void ampere_fp32_matmul(const ggml_tensor *result, const at::Tensor &left, const at::Tensor &right,
                               at::Tensor &output, std::map<std::string, int> &counts,
                               bool forced_cublas = false) {
    const auto policy = trellis_mlu::ampere_f32_policy(result, forced_cublas);
    const auto rhs = right.to(at::kFloat);
    const auto lhs = left.to(at::kFloat).transpose(-1, -2);
    at::Tensor product;
    {
        const trellis_mlu::ScopedTF32 scope(policy);
        product = at::matmul(rhs, lhs);
    }
    if (at::globalContext().allowTF32CuBLAS()) {
        throw std::runtime_error("GGML matmul did not restore the default precision policy");
    }
    counts[trellis_mlu::allows_tf32(policy) ? "MUL_MAT_F32_TF32_ALLOWED" : "MUL_MAT_F32_TF32_DISABLED"]++;
    output.copy_(product);
}

static ggml_status graph(ggml_backend_t, ggml_cgraph *g) {
    const char *current_op = "none";
    int current_node = -1;
    try {
        trellis_mlu::require_generation_thread();
        std::map<std::string, int> counts;
        for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
            auto *t = ggml_graph_node(g, i);
            current_node = i;
            current_op = ggml_op_name(t->op);
            counts[current_op]++;
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)
                continue;
            if (t->op == GGML_OP_CPY && t->src[0] && t->src[0]->type == GGML_TYPE_Q4_0 &&
                t->type == GGML_TYPE_F32) {
                trellis_mlu_copy_q4_0_f32(t);
                counts["CPY_Q4_0_F32"]++;
                continue;
            }
            auto o = view(t);
            if (t->op == GGML_OP_ARANGE) {
                float p[3];
                std::memcpy(p, t->op_params, sizeof(p));
                auto values = at::arange(t->ne[0], o.options()) * p[2] + p[0];
                o.copy_(values.reshape(o.sizes()));
                continue;
            }
            if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[0]->type == GGML_TYPE_Q4_0) {
                // The archived SM80 build uses the quantized vector path up to eight columns.
                constexpr int ampere_mmvq_max_columns = 8;
                if (!t->src[1] || !t->src[0]->buffer) {
                    throw std::runtime_error("missing Q4_0 GGML source or device buffer");
                }
                const auto *weight = t->src[0];
                const bool unsafe_compute_view =
                    weight->view_src &&
                    ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    ggml_nbytes(weight) != ggml_backend_buffer_get_alloc_size(weight->buffer, weight);
                if (unsafe_compute_view) {
                    throw std::runtime_error("Q4_0 layout requires the separate A100 cuBLAS branch");
                }
                const bool mmq = t->src[1]->ne[1] > ampere_mmvq_max_columns;
                counts[mmq ? "Q4_0_MMQ" : "Q4_0_MMVQ"]++;
                trellis_mlu_mul_mat_q4_0(t, mmq);
                continue;
            }
            auto a = view(t->src[0]);
            switch (t->op) {
            case GGML_OP_MUL_MAT: {
                auto b = view(t->src[1]);
                if (a.size(0) > b.size(0) || a.size(1) > b.size(1) || b.size(0) % a.size(0) ||
                    b.size(1) % a.size(1))
                    throw std::runtime_error("invalid batched matmul shape");
                if (a.size(0) != b.size(0))
                    a = at::repeat_interleave(a, b.size(0) / a.size(0), 0);
                if (a.size(1) != b.size(1))
                    a = at::repeat_interleave(a, b.size(1) / a.size(1), 1);
                if (a.scalar_type() == at::kHalf) {
                    switch (ampere_half_matmul(t)) {
                    case HalfMatmul::Mmvf: {
                        if (t->op_params[0] != GGML_PREC_DEFAULT || ggml_n_dims(t->src[0]) > 2 ||
                            ggml_n_dims(t->src[1]) > 2 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1 ||
                            !o.is_contiguous()) {
                            throw std::runtime_error("unsupported Ampere FP16 MMVF layout or precision");
                        }
                        auto output = o.reshape({t->ne[0]});
                        counts["MUL_MAT_MMVF_F16"]++;
                        trellis_mlu_mul_mat_vec_f16(a.reshape({a.size(2), a.size(3)}), b.reshape({b.size(3)}),
                                                    output);
                        break;
                    }
                    case HalfMatmul::Mmf:
                        counts["MUL_MAT_MMF_F16_F32_ACC"]++;
                        trellis_mlu_mul_mat_f16(b.to(at::kHalf), a, o, true);
                        break;
                    case HalfMatmul::F16Cublas:
                        counts["MUL_MAT_CUBLAS_F16_ACC"]++;
                        trellis_mlu_mul_mat_f16(b.to(at::kHalf), a, o, false);
                        break;
                    case HalfMatmul::F32Cublas:
                        ampere_fp32_matmul(t, a, b, o, counts, true);
                        break;
                    }
                } else {
                    ampere_fp32_matmul(t, a, b, o, counts);
                }
                break;
            }
            case GGML_OP_ADD: {
                auto b = view(t->src[1]);
                o.copy_(a + repeat_to(b, a));
                break;
            }
            case GGML_OP_SUB: {
                auto b = view(t->src[1]);
                o.copy_(a - repeat_to(b, a));
                break;
            }
            case GGML_OP_MUL: {
                auto b = view(t->src[1]);
                o.copy_(a * repeat_to(b, a));
                break;
            }
            case GGML_OP_REPEAT:
                o.copy_(repeat_to(a, o));
                break;
            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_DUP:
                o.copy_(a);
                break;
            case GGML_OP_IM2COL_3D: {
                int p[10];
                std::memcpy(p, t->op_params, sizeof(p));
                auto x = view(t->src[1]);
                int64_t ic = p[9];
                if (ic <= 0 || x.size(0) % ic)
                    throw std::runtime_error("invalid im2col3d channels");
                int64_t n = x.size(0) / ic, d = x.size(1), h = x.size(2), w = x.size(3);
                int64_t kd = t->src[0]->ne[2], kh = t->src[0]->ne[1], kw = t->src[0]->ne[0];
                auto padded = at::zeros({n, ic, d + 2 * p[5], h + 2 * p[4], w + 2 * p[3]}, x.options());
                padded.slice(2, p[5], p[5] + d)
                    .slice(3, p[4], p[4] + h)
                    .slice(4, p[3], p[3] + w)
                    .copy_(x.reshape({n, ic, d, h, w}));
                auto windows = padded.unfold(2, (kd - 1) * p[8] + 1, p[2])
                                   .unfold(3, (kh - 1) * p[7] + 1, p[1])
                                   .unfold(4, (kw - 1) * p[6] + 1, p[0]);
                windows = windows.slice(5, 0, (kd - 1) * p[8] + 1, p[8])
                              .slice(6, 0, (kh - 1) * p[7] + 1, p[7])
                              .slice(7, 0, (kw - 1) * p[6] + 1, p[6]);
                o.copy_(windows.permute({0, 2, 3, 4, 1, 5, 6, 7}).reshape(o.sizes()));
                break;
            }
            case GGML_OP_IM2COL: {
                int p[7];
                std::memcpy(p, t->op_params, sizeof(p));
                if (p[6] != 1)
                    throw std::runtime_error("only 2D im2col supported");
                auto input = view(t->src[1]);
                auto cols = at::im2col(input, {t->src[0]->ne[1], t->src[0]->ne[0]}, {p[5], p[4]},
                                       {p[3], p[2]}, {p[1], p[0]});
                o.copy_(cols.transpose(1, 2).reshape(o.sizes()));
                break;
            }
            case GGML_OP_SET_ROWS: {
                auto *idx = t->src[1];
                if (idx->ne[1] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1)
                    throw std::runtime_error("batched set_rows indices unsupported");
                auto indices = view(idx).reshape({-1}).to(at::kLong);
                o.index_copy_(-2, indices, a);
                break;
            }
            case GGML_OP_PAD: {
                int p[9];
                std::memcpy(p, t->op_params, sizeof(p));
                if (p[8])
                    throw std::runtime_error("circular padding unsupported");
                o.zero_();
                auto dst = o;
                for (int j = 0; j < 4; j++) {
                    if (p[2 * j] < 0 || p[2 * j + 1] < 0)
                        throw std::runtime_error("negative padding unsupported");
                    dst = dst.slice(3 - j, p[2 * j], p[2 * j] + t->src[0]->ne[j]);
                }
                dst.copy_(a);
                break;
            }
            case GGML_OP_GET_ROWS: {
                auto index = view(t->src[1]);
                if (t->src[1]->type != GGML_TYPE_I32 || t->src[1]->ne[1] != 1 || t->src[1]->ne[2] != 1 ||
                    t->src[1]->ne[3] != 1 || a.size(0) != 1 || a.size(1) != 1)
                    throw std::runtime_error("only 2D get_rows + 1D I32 indices implemented");
                auto indices = index.reshape({-1}).to(at::kLong);
                o.copy_(a.index_select(-2, indices).reshape(o.sizes()));
                break;
            }
            case GGML_OP_CONCAT: {
                int axis;
                std::memcpy(&axis, t->op_params, sizeof(axis));
                if (axis < 0 || axis > 3)
                    throw std::runtime_error("invalid concat dimension");
                o.copy_(at::cat({a, view(t->src[1])}, 3 - axis));
                break;
            }
            case GGML_OP_SCALE: {
                float scale;
                std::memcpy(&scale, t->op_params, sizeof(scale));
                o.copy_(a * scale);
                break;
            }
            case GGML_OP_FLASH_ATTN_EXT: {
                float params[3];
                std::memcpy(params, t->op_params, sizeof(params));
                if (params[1] != 0 || params[2] != 0 || t->op_params[3] != GGML_PREC_F32 ||
                    t->op_params[4] != 0 || !t->src[3] || t->src[4]) {
                    throw std::runtime_error(
                        "FlashAttention arguments differ from the original GSO FP32 accumulation route");
                }
                counts[a.size(2) == 1 ? "FLASH_ATTN_VEC_BF16_F32_ACC" : "FLASH_ATTN_MMA_F16_F32_ACC"]++;
                trellis_mlu_flash_attention(a, view(t->src[1]), view(t->src[2]), view(t->src[3]), o,
                                            params[0]);
                break;
            }
            case GGML_OP_RMS_NORM: {
                float eps;
                std::memcpy(&eps, t->op_params, sizeof(eps));
                o.copy_(a * at::rsqrt(a.square().mean(-1, true) + eps));
                break;
            }
            case GGML_OP_SOFT_MAX: {
                float params[2];
                std::memcpy(params, t->op_params, sizeof(params));
                if (params[1] != 0 || t->src[2])
                    throw std::runtime_error("softmax ALiBi and sinks not supported");
                auto logits = a * params[0];
                if (t->src[1]) {
                    auto mask = view(t->src[1]);
                    if (mask.size(2) != a.size(2))
                        throw std::runtime_error("padded softmax masks not supported");
                    logits = logits + repeat_to(mask, a);
                }
                o.copy_(at::softmax(logits, -1));
                break;
            }
            case GGML_OP_NORM: {
                float eps;
                std::memcpy(&eps, t->op_params, sizeof(eps));
                auto mean = a.mean(-1, true);
                auto diff = a - mean;
                auto variance = diff.square().mean(-1, true);
                o.copy_(diff * at::rsqrt(variance + eps));
                break;
            }
            case GGML_OP_UNARY: {
                switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_SILU:
                    o.copy_(at::silu(a));
                    break;
                case GGML_UNARY_OP_GELU:
                    o.copy_(at::gelu(a, "tanh"));
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    o.copy_(at::gelu(a, "none"));
                    break;
                case GGML_UNARY_OP_STEP:
                    o.copy_((a > 0).to(a.scalar_type()));
                    break;
                default:
                    throw std::runtime_error("unsupported unary");
                }
                break;
            }
            default:
                throw std::runtime_error(std::string("unsupported ggml op ") + ggml_op_name(t->op));
            }
        }
        check(cnrtSyncDevice());
        for (const auto &[op, n] : counts)
            std::fprintf(stderr, "MLU_GRAPH_OP %s %d\n", op.c_str(), n);
        return GGML_STATUS_SUCCESS;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ggml-mlu] node=%d op=%s error=%s\n", current_node, current_op, e.what());
        return GGML_STATUS_FAILED;
    }
}
static void free_backend(ggml_backend_t b) { delete b; }
extern "C" ggml_backend_t ggml_mlu_init() {
    try {
        check(cnrtSetDevice(0));
        static ggml_guid id = {0x57, 0x2a, 0x11};
        buft.iface.get_name = bufname;
        buft.iface.alloc_buffer = alloc;
        buft.iface.get_alignment = align;
        buft.device = &dev;
        dev.iface.get_buffer_type = get_buft;
        ggml_backend_i i{};
        i.get_name = name;
        i.free = free_backend;
        i.graph_compute = graph;
        return new ggml_backend{&id, i, &dev, nullptr};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ggml-mlu] init: %s\n", e.what());
        return nullptr;
    }
}
// Dynamic registration for one visible MLU. Still a limited prototype.
static ggml_backend_reg reg{};
static const char *reg_name(ggml_backend_reg_t) { return "MLU"; }
static size_t dev_count(ggml_backend_reg_t) {
    unsigned int n = 0;
    return cnrtGetDeviceCount(&n) == cnrtSuccess && n > 0 ? 1 : 0;
}
static ggml_backend_dev_t dev_get(ggml_backend_reg_t, size_t i) { return i == 0 ? &dev : nullptr; }
static const char *device_name(ggml_backend_dev_t) { return "MLU0"; }
static const char *description(ggml_backend_dev_t) { return "Cambricon MLU via torch_mlu"; }
static void memory(ggml_backend_dev_t, size_t *free, size_t *total) {
    if (cnrtMemGetInfo(free, total) != cnrtSuccess) {
        *free = 0;
        *total = 0;
    }
}
static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void props(ggml_backend_dev_t d, ggml_backend_dev_props *p) {
    *p = {};
    p->name = device_name(d);
    p->description = description(d);
    p->type = dev_type(d);
    memory(d, &p->memory_free, &p->memory_total);
}
static ggml_backend_t dev_init(ggml_backend_dev_t, const char *) { return ggml_mlu_init(); }
static bool supports(ggml_backend_dev_t, const ggml_tensor *t) {
    if (!t || !(t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 ||
                t->type == GGML_TYPE_I32))
        return false;
    switch (t->op) {
    case GGML_OP_NONE:
    case GGML_OP_VIEW:
    case GGML_OP_RESHAPE:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
    case GGML_OP_MUL_MAT:
    case GGML_OP_ADD:
    case GGML_OP_SUB:
    case GGML_OP_MUL:
    case GGML_OP_CONT:
    case GGML_OP_CPY:
    case GGML_OP_DUP:
    case GGML_OP_GET_ROWS:
    case GGML_OP_PAD:
    case GGML_OP_REPEAT:
    case GGML_OP_SET_ROWS:
    case GGML_OP_ARANGE:
    case GGML_OP_IM2COL_3D:
    case GGML_OP_IM2COL:
    case GGML_OP_CONCAT:
    case GGML_OP_SCALE:
    case GGML_OP_NORM:
    case GGML_OP_FLASH_ATTN_EXT:
    case GGML_OP_RMS_NORM:
    case GGML_OP_SOFT_MAX:
        return true;
    case GGML_OP_UNARY: {
        auto u = ggml_get_unary_op(t);
        return u == GGML_UNARY_OP_SILU || u == GGML_UNARY_OP_GELU || u == GGML_UNARY_OP_GELU_ERF ||
               u == GGML_UNARY_OP_STEP;
    }
    default:
        return false;
    }
}
static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &buft; }
extern "C" ggml_backend_reg_t ggml_backend_init() {
    if (!dev_count(nullptr))
        return nullptr;
    reg.api_version = GGML_BACKEND_API_VERSION;
    reg.iface.get_name = reg_name;
    reg.iface.get_device_count = dev_count;
    reg.iface.get_device = dev_get;
    dev.reg = &reg;
    dev.iface.get_name = device_name;
    dev.iface.get_description = description;
    dev.iface.get_memory = memory;
    dev.iface.get_type = dev_type;
    dev.iface.get_props = props;
    dev.iface.init_backend = dev_init;
    dev.iface.get_buffer_type = get_buft;
    dev.iface.supports_op = supports;
    dev.iface.supports_buft = supports_buft;
    buft.iface.get_name = bufname;
    buft.iface.alloc_buffer = alloc;
    buft.iface.get_alignment = align;
    buft.device = &dev;
    return &reg;
}
