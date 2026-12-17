// Tensor views borrow ggml storage until the graph synchronizes.
#include <Python.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/embed.h>

#include "ggml-mlu.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include <ATen/ATen.h>
#include <cnrt.h>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <stdexcept>

namespace py = pybind11;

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
    check(cnrtMemcpy(static_cast<char *>(t->data) + off, const_cast<void *>(p), n,
                     cnrtMemcpyHostToDev));
}

static void get(ggml_backend_buffer_t, const ggml_tensor *t, void *p, size_t off, size_t n) {
    check(cnrtSyncDevice());
    check(cnrtMemcpy(p, static_cast<char *>(t->data) + off, n, cnrtMemcpyDevToHost));
}

static void clear(ggml_backend_buffer_t b, uint8_t value) {
    check(cnrtMemset(b->context, value, b->size));
}

static void fill(ggml_backend_buffer_t, ggml_tensor *t, uint8_t v, size_t off, size_t n) {
    check(cnrtMemset(static_cast<char *>(t->data) + off, v, n));
}

static ggml_backend_buffer_t alloc(ggml_backend_buffer_type_t t, size_t n) {
    void *p = nullptr;
    check(cnrtMalloc(&p, n ? n : 256));
    ggml_backend_buffer_i i{};
    i.free_buffer = free_buf;
    i.get_base = base;
    i.set_tensor = set;
    i.get_tensor = get;
    i.clear = clear;
    i.memset_tensor = fill;
    return ggml_backend_buffer_init(t, i, p, n);
}

static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return &buft; }

static at::Tensor view(ggml_tensor *t) {
    if (!t || !t->data)
        throw std::runtime_error("missing tensor data");
    auto buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (!buf || ggml_backend_buffer_get_type(buf) != &buft)
        throw std::runtime_error("foreign ggml allocation");
    if (t->type == GGML_TYPE_Q8_0) {
        if (!ggml_is_contiguous(t) || t->ne[0] % 32 || t->ne[2] != 1 || t->ne[3] != 1 ||
            ggml_type_size(t->type) != 34)
            throw std::runtime_error("unexpected Q8_0 layout");
        return at::from_blob(t->data, {t->ne[1], t->ne[0] / 32, 34},
                             at::TensorOptions().dtype(at::kChar).device(
                                 c10::Device(c10::DeviceType::PrivateUse1, 0)));
    }
    at::ScalarType dtype;
    size_t size;
    switch (t->type) {
    case GGML_TYPE_I64:
        dtype = at::kLong;
        size = 8;
        break;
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
                         {int64_t(t->nb[3] / size), int64_t(t->nb[2] / size),
                          int64_t(t->nb[1] / size), int64_t(t->nb[0] / size)},
                         o);
}

static bool supports(ggml_backend_dev_t, const ggml_tensor *t) {
    switch (t->op) {
    case GGML_OP_NONE:
    case GGML_OP_VIEW:
    case GGML_OP_RESHAPE:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
    case GGML_OP_MUL_MAT:
    case GGML_OP_ADD:
    case GGML_OP_MUL:
    case GGML_OP_CONT:
    case GGML_OP_CPY:
    case GGML_OP_DUP:
    case GGML_OP_GET_ROWS:
    case GGML_OP_PAD:
    case GGML_OP_REPEAT:
    case GGML_OP_SET_ROWS:
    case GGML_OP_IM2COL:
    case GGML_OP_CONCAT:
    case GGML_OP_SCALE:
    case GGML_OP_NORM:
    case GGML_OP_FLASH_ATTN_EXT:
    case GGML_OP_RMS_NORM:
    case GGML_OP_ROPE:
    case GGML_OP_UPSCALE:
        return true;
    case GGML_OP_UNARY: {
        auto u = ggml_get_unary_op(t);
        return u == GGML_UNARY_OP_SILU || u == GGML_UNARY_OP_GELU || u == GGML_UNARY_OP_GELU_ERF;
    }
    case GGML_OP_GLU:
        return ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU;
    default:
        return false;
    }
}

static ggml_status graph(ggml_backend_t, ggml_cgraph *g) {
    py::gil_scoped_acquire lock;
    const char *op = "init";
    int i = 0;
    try {
        auto dispatch = py::module_::import("qwen3vl_ops").attr("execute");
        for (; i < ggml_graph_n_nodes(g); ++i) {
            auto *t = ggml_graph_node(g, i);
            if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(t))
                continue;
            switch (t->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                continue;
            default:
                break;
            }
            op = ggml_op_name(t->op);
            if (!supports(&dev, t))
                throw std::runtime_error("unsupported graph node");
            if (t->op == GGML_OP_UNARY)
                op = ggml_unary_op_name(ggml_get_unary_op(t));
            if (t->op == GGML_OP_GLU)
                op = ggml_glu_op_name(ggml_get_glu_op(t));
            py::list inputs;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (t->src[j])
                    inputs.append(view(t->src[j]));
                else if (j < 5)
                    inputs.append(py::none());
                if (j >= 5 && t->src[j])
                    throw std::runtime_error("extra input");
            }
            dispatch(op, view(t), inputs,
                     py::bytes(reinterpret_cast<const char *>(t->op_params), sizeof(t->op_params)));
        }
        check(cnrtSyncDevice());
        return GGML_STATUS_SUCCESS;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MLU node=%d op=%s %s\n", i, op, e.what());
        std::abort();
    }
}

static void free_backend(ggml_backend_t b) { delete b; }

static ggml_backend_t mlu_init() {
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

static ggml_backend_reg reg{};

static const char *reg_name(ggml_backend_reg_t) { return "MLU"; }

static size_t dev_count(ggml_backend_reg_t) {
    unsigned int n = 0;
    return cnrtGetDeviceCount(&n) == cnrtSuccess && n == 1 ? 1 : 0;
}

static ggml_backend_dev_t dev_get(ggml_backend_reg_t, size_t i) { return i == 0 ? &dev : nullptr; }

static const char *device_name(ggml_backend_dev_t) { return "MLU0"; }

static const char *description(ggml_backend_dev_t) { return "Qwen3-VL Q8_0 MLU"; }

static void memory(ggml_backend_dev_t, size_t *free, size_t *total) {
    if (cnrtMemGetInfo(free, total) != cnrtSuccess) {
        *free = 0;
        *total = 0;
    }
}

static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void props(ggml_backend_dev_t d, ggml_backend_dev_props *p) {
    *p = {};
    p->name = device_name(d);
    p->description = description(d);
    p->type = dev_type(d);
    memory(d, &p->memory_free, &p->memory_total);
}

static ggml_backend_t dev_init(ggml_backend_dev_t, const char *) { return mlu_init(); }

static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &buft; }

static ggml_backend_reg_t mlu_registry() {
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

void register_mlu() {
    auto registry = mlu_registry();
    if (!registry) {
        std::fprintf(stderr, "Qwen3-VL requires one visible MLU\n");
        std::exit(78);
    }
    check(cnrtSetDevice(0));
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.install_signal_handlers = 0;
    auto status =
        PyConfig_SetBytesString(&config, &config.program_name, "/torch/venv3/pytorch/bin/python");
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    if (PyStatus_Exception(status))
        Py_ExitStatusException(status);
    PyConfig_Clear(&config);
    if (PyRun_SimpleString("import qwen3vl_ops; qwen3vl_ops.start()"))
        std::exit(79);
    PyEval_SaveThread();
    ggml_backend_register(registry);
}
