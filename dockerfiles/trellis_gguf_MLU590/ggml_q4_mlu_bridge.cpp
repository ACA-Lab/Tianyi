#include "ggml.h"

#include <ATen/ATen.h>
#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

struct PythonObjectDeleter {
    void operator()(PyObject *object) const { Py_XDECREF(object); }
};
using PythonObject = std::unique_ptr<PyObject, PythonObjectDeleter>;

class PythonLock {
  public:
    PythonLock() : state_(PyGILState_Ensure()) {}
    ~PythonLock() { PyGILState_Release(state_); }

  private:
    PyGILState_STATE state_;
};

void initialize_python() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (Py_IsInitialized()) {
            return;
        }
        PyConfig config;
        PyConfig_InitPythonConfig(&config);
        PyStatus status =
            PyConfig_SetBytesString(&config, &config.program_name, "/torch/venv3/pytorch/bin/python");
        if (!PyStatus_Exception(status)) {
            status = Py_InitializeFromConfig(&config);
        }
        const bool failed = PyStatus_Exception(status);
        const std::string reason = status.err_msg ? status.err_msg : "unknown initialization error";
        PyConfig_Clear(&config);
        if (failed) {
            throw std::runtime_error("cannot initialize the pinned Q4 operator Python: " + reason);
        }
        PyEval_SaveThread();
    });
}

void require_python(bool success, const char *message) {
    if (!success) {
        if (PyErr_Occurred()) {
            PyErr_Print();
        }
        throw std::runtime_error(message);
    }
}

PythonObject import_callable(const char *module_name, const char *name) {
    PythonObject module(PyImport_ImportModule(module_name));
    require_python(static_cast<bool>(module), "cannot import the pinned GGML MLU device operator");
    PythonObject function(PyObject_GetAttrString(module.get(), name));
    require_python(function && PyCallable_Check(function.get()), "missing GGML MLU device operator entry");
    return function;
}

} // namespace

// The caller owns the active GGML device buffers and selects the A100 branch.
// This entry keeps those buffers in place and submits MLU arithmetic on them.
void trellis_mlu_mul_mat_q4_0(ggml_tensor *result, bool mmq) {
    const ggml_tensor *weights = result ? result->src[0] : nullptr;
    const ggml_tensor *activations = result ? result->src[1] : nullptr;
    if (!weights || !activations || !weights->data || !activations->data || !result->data ||
        result->op != GGML_OP_MUL_MAT || weights->type != GGML_TYPE_Q4_0 ||
        activations->type != GGML_TYPE_F32 || result->type != GGML_TYPE_F32 || ggml_n_dims(weights) > 2 ||
        ggml_n_dims(activations) > 2 || ggml_n_dims(result) > 2 || !ggml_is_contiguous(weights) ||
        !ggml_is_contiguous(result)) {
        throw std::runtime_error("unsupported packed-Q4 GGML MLU matrix layout");
    }

    const int64_t width = weights->ne[0];
    const int64_t rows = weights->ne[1];
    const int64_t tokens = activations->ne[1];
    constexpr int64_t block_width = 32;
    constexpr int64_t block_bytes = 18;
    if (width <= 0 || width % block_width || rows <= 0 || tokens <= 0 || activations->ne[0] != width ||
        result->ne[0] != rows || result->ne[1] != tokens || activations->nb[0] % sizeof(float) ||
        activations->nb[1] % sizeof(float)) {
        throw std::runtime_error("invalid Q4_0 matrix dimensions or activation stride");
    }

    initialize_python();
    PythonLock lock;
    const auto function = import_callable("ggml_q4_matmul_mlu", "mul_mat_q4_0");

    const auto device = at::TensorOptions().device(c10::Device(c10::DeviceType::PrivateUse1, 0));
    at::Tensor packed =
        at::from_blob(weights->data, {rows, width / block_width, block_bytes}, device.dtype(at::kByte));
    at::Tensor input = at::from_blob(activations->data, {tokens, width},
                                     {static_cast<int64_t>(activations->nb[1] / sizeof(float)),
                                      static_cast<int64_t>(activations->nb[0] / sizeof(float))},
                                     device.dtype(at::kFloat));
    at::Tensor output = at::from_blob(result->data, {tokens, rows}, device.dtype(at::kFloat));

    PythonObject py_weights(THPVariable_Wrap(packed));
    PythonObject py_input(THPVariable_Wrap(input));
    PythonObject py_output(THPVariable_Wrap(output));
    require_python(py_weights && py_input && py_output, "cannot wrap the resident GGML device buffers");
    PythonObject arguments(PyTuple_Pack(3, py_weights.get(), py_input.get(), py_output.get()));
    PythonObject keywords(PyDict_New());
    require_python(arguments && keywords, "cannot allocate Q4 device operator arguments");
    require_python(PyDict_SetItemString(keywords.get(), "mmq", mmq ? Py_True : Py_False) == 0,
                   "cannot pass the selected Q4 arithmetic branch");
    PythonObject returned(PyObject_Call(function.get(), arguments.get(), keywords.get()));
    require_python(static_cast<bool>(returned), "Q4 device operator failed");
}

void trellis_mlu_copy_q4_0_f32(ggml_tensor *result) {
    const ggml_tensor *source = result ? result->src[0] : nullptr;
    if (!source || !source->data || !result->data || result->op != GGML_OP_CPY ||
        source->type != GGML_TYPE_Q4_0 || result->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(source, result) || !ggml_is_contiguous(source) || !ggml_is_contiguous(result) ||
        ggml_n_dims(source) > 2 || source->ne[0] % 32 != 0) {
        throw std::runtime_error("unsupported Q4_0 to FP32 copy layout");
    }
    const int64_t blocks = ggml_nelements(source) / 32;
    if (blocks <= 0 || blocks > 65535)
        throw std::runtime_error("Q4_0 copy grid is outside the verified range");

    initialize_python();
    PythonLock lock;
    const auto function = import_callable("ggml_q4_matmul_mlu", "copy_q4_0_f32");
    const auto device = at::TensorOptions().device(c10::Device(c10::DeviceType::PrivateUse1, 0));
    auto packed = at::from_blob(source->data, {blocks, 18}, device.dtype(at::kByte));
    auto output = at::from_blob(result->data, {blocks, 32}, device.dtype(at::kFloat));
    const PythonObject py_packed(THPVariable_Wrap(packed));
    const PythonObject py_output(THPVariable_Wrap(output));
    require_python(py_packed && py_output, "cannot wrap Q4_0 copy buffers");
    const PythonObject args(PyTuple_Pack(2, py_packed.get(), py_output.get()));
    require_python(static_cast<bool>(args), "cannot allocate Q4_0 copy arguments");
    const PythonObject returned(PyObject_CallObject(function.get(), args.get()));
    require_python(static_cast<bool>(returned), "Q4_0 to FP32 device copy failed");
}

void trellis_mlu_mul_mat_vec_f16(const at::Tensor &matrix, const at::Tensor &vector, at::Tensor &output) {
    initialize_python();
    PythonLock lock;
    const auto function = import_callable("ggml_mmvf_mlu", "mul_mat_vec_f16");
    const PythonObject py_matrix(THPVariable_Wrap(matrix));
    const PythonObject py_vector(THPVariable_Wrap(vector));
    const PythonObject py_output(THPVariable_Wrap(output));
    require_python(py_matrix && py_vector && py_output, "cannot wrap the resident GGML MMVF buffers");
    const PythonObject returned(PyObject_CallFunctionObjArgs(function.get(), py_matrix.get(), py_vector.get(),
                                                             py_output.get(), nullptr));
    require_python(static_cast<bool>(returned), "MMVF device operator failed");
}

void trellis_mlu_flash_attention(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
                                 const at::Tensor &mask, at::Tensor &output, float scale) {
    initialize_python();
    PythonLock lock;
    const auto function = import_callable("ggml_flash_attention", "flash_attention");
    const PythonObject q(THPVariable_Wrap(query));
    const PythonObject k(THPVariable_Wrap(key));
    const PythonObject v(THPVariable_Wrap(value));
    const PythonObject kq_mask(THPVariable_Wrap(mask));
    const PythonObject out(THPVariable_Wrap(output));
    const PythonObject factor(PyFloat_FromDouble(scale));
    require_python(q && k && v && kq_mask && out && factor, "cannot wrap the GGML FlashAttention buffers");
    const PythonObject returned(PyObject_CallFunctionObjArgs(
        function.get(), q.get(), k.get(), v.get(), kq_mask.get(), out.get(), factor.get(), nullptr));
    require_python(static_cast<bool>(returned), "GGML FlashAttention device operator failed");
}
