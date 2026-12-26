#include "mlu_bootstrap.h"

#include <Python.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace trellis {
namespace {

constexpr char python_path[] = "/torch/venv3/pytorch/bin/python";
constexpr char torch_mlu_path[] = "/torch/venv3/pytorch/lib/python3.12/site-packages/torch_mlu/__init__.py";
constexpr char deform_path[] = "/opt/tianyi/trellis-cpp/libdeform.so";
constexpr char deform_sha256[] = TRELLIS_DEFORM_SHA256;
constexpr char deform_symbol[] = "_ZN7trellis17deform_conv2d_mluEPKfiiiS1_S1_S1_S1_iiPfi";

using Deform = void (*)(const float *, int, int, int, const float *, const float *, const float *,
                        const float *, int, int, float *, int);
using PyRef = std::unique_ptr<PyObject, decltype(&Py_DecRef)>;

struct Gil {
    PyGILState_STATE state = PyGILState_Ensure();
    ~Gil() { PyGILState_Release(state); }
};

struct File {
    explicit File(int descriptor) : fd(descriptor) {}
    ~File() {
        if (fd >= 0)
            close(fd);
    }
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    int fd;
};

std::unique_ptr<File> verified_deform_file;
std::once_flag bind_deform_once;
Deform mlu_deform = nullptr;

PyRef checked(PyObject *object, const char *description) {
    if (!object) {
        PyErr_Print();
        throw std::runtime_error(description);
    }
    return PyRef(object, Py_DecRef);
}

void initialize_python() {
    if (Py_IsInitialized()) {
        throw std::runtime_error("Python initialized before the MLU bootstrap");
    }
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, python_path);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    const std::string error =
        PyStatus_Exception(status) ? (status.err_msg ? status.err_msg : "Python bootstrap failed") : "";
    PyConfig_Clear(&config);
    if (!error.empty())
        throw std::runtime_error(error);
    PyEval_SaveThread();
}

void require_deform_fp32() {
    if (gettid() != getpid()) {
        throw std::runtime_error("BiRefNet deform requires the generation main thread");
    }
    const auto *value = std::getenv("TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE");
    if (!value || std::strcmp(value, "0") != 0) {
        throw std::runtime_error("MLU launch requires the pre-import TF32 override to be 0");
    }
}

void verify_deform_fp32(const char *phase) {
    require_deform_fp32();
    const Gil gil;
    auto torch = checked(PyImport_ImportModule("torch"), "cannot read torch precision");
    auto backends = checked(PyObject_GetAttrString(torch.get(), "backends"), "missing torch.backends");
    auto mlu = checked(PyObject_GetAttrString(backends.get(), "mlu"), "missing torch.backends.mlu");
    auto matmul = checked(PyObject_GetAttrString(mlu.get(), "matmul"), "missing MLU matmul policy");
    auto allow = checked(PyObject_GetAttrString(matmul.get(), "allow_tf32"), "missing MLU TF32 readback");
    if (allow.get() != Py_False) {
        throw std::runtime_error("BiRefNet FP32 route observed TF32 enabled");
    }
    std::fprintf(stderr, "[trellis-mlu] phase=%s env_tf32=0 aten_matmul_allow_tf32=false\n", phase);
}

void verify_python_registration() {
    auto sys = checked(PyImport_ImportModule("sys"), "import sys failed");
    auto executable = checked(PyObject_GetAttrString(sys.get(), "executable"), "missing sys.executable");
    if (PyUnicode_CompareWithASCIIString(executable.get(), python_path) != 0) {
        throw std::runtime_error("embedded Python executable does not match the configured interpreter");
    }
    auto torch_mlu = checked(PyImport_ImportModule("torch_mlu"), "early import torch_mlu failed");
    auto origin = checked(PyObject_GetAttrString(torch_mlu.get(), "__file__"), "missing torch_mlu origin");
    if (PyUnicode_CompareWithASCIIString(origin.get(), torch_mlu_path) != 0) {
        throw std::runtime_error("torch_mlu origin does not match the configured environment");
    }
    auto torch = checked(PyImport_ImportModule("torch"), "import torch failed after torch_mlu");
    auto registered = checked(PyObject_GetAttrString(torch.get(), "mlu"), "torch.mlu was not registered");
    auto provided = checked(PyObject_GetAttrString(torch_mlu.get(), "mlu"), "missing torch_mlu.mlu");
    auto native = checked(PyObject_GetAttrString(torch_mlu.get(), "_MLUC"), "missing torch_mlu._MLUC");
    if (registered.get() != provided.get()) {
        throw std::runtime_error("registered torch.mlu does not match torch_mlu.mlu");
    }
}

void verify_deform_sha256(int fd) {
    if (lseek(fd, 0, SEEK_SET) < 0)
        throw std::runtime_error("cannot seek deform file");
    auto io = checked(PyImport_ImportModule("io"), "import io failed");
    auto open = checked(PyObject_GetAttrString(io.get(), "open"), "missing io.open");
    auto args = checked(Py_BuildValue("(is)", fd, "rb"), "cannot build deform descriptor arguments");
    auto kwargs = checked(Py_BuildValue("{s:O}", "closefd", Py_False), "cannot retain deform descriptor");
    auto file = checked(PyObject_Call(open.get(), args.get(), kwargs.get()), "cannot read deform descriptor");
    auto hashlib = checked(PyImport_ImportModule("hashlib"), "import hashlib failed");
    auto hash = checked(PyObject_CallMethod(hashlib.get(), "file_digest", "Os", file.get(), "sha256"),
                        "cannot hash deform descriptor");
    auto digest =
        checked(PyObject_CallMethod(hash.get(), "hexdigest", nullptr), "cannot encode deform SHA256");
    if (PyUnicode_CompareWithASCIIString(digest.get(), deform_sha256) != 0) {
        throw std::runtime_error("deform SHA256 mismatch");
    }
}

void bind_mlu_deform() {
    if (!verified_deform_file)
        throw std::runtime_error("MLU bootstrap has not been completed");
    const int fd = verified_deform_file->fd;
    {
        const Gil gil;
        verify_deform_sha256(fd);
    }
    const std::string fd_path = "/proc/self/fd/" + std::to_string(fd);
    void *handle = dlopen(fd_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle)
        throw std::runtime_error(std::string("cannot load deform: ") + dlerror());

    dlerror();
    void *symbol = dlsym(handle, deform_symbol);
    const char *error = dlerror();
    Dl_info origin{};
    struct stat expected{}, resolved{};
    if (error || !symbol || !dladdr(symbol, &origin) || !origin.dli_fname || fstat(fd, &expected) ||
        stat(origin.dli_fname, &resolved) || expected.st_dev != resolved.st_dev ||
        expected.st_ino != resolved.st_ino) {
        dlclose(handle);
        throw std::runtime_error("deform ABI symbol missing or resolved from the wrong file");
    }
    // Keep the native handle resident for the lifetime of the process.
    mlu_deform = reinterpret_cast<Deform>(symbol);
    std::fprintf(stderr, "[trellis-mlu-bootstrap] verified deform ABI bound\n");
}

} // namespace

void prepare_mlu_runtime() {
    require_deform_fp32();
    auto file = std::make_unique<File>(open(deform_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    struct stat metadata{};
    if (file->fd < 0 || fstat(file->fd, &metadata) || !S_ISREG(metadata.st_mode)) {
        throw std::runtime_error("cannot open regular deform file at the configured path");
    }

    initialize_python();
    const Gil gil;
    verify_python_registration();
    verify_deform_fp32("before_backend_load");
    verify_deform_sha256(file->fd);
    verified_deform_file = std::move(file);
    std::fprintf(stderr, "[trellis-mlu-bootstrap] torch.mlu registered and deform SHA verified\n");
}

void deform_conv2d_mlu(const float *x, int channels, int height, int width, const float *offsets,
                       const float *mask, const float *weight, const float *bias, int output_channels,
                       int kernel_size, float *out, int gpu) {
    verify_deform_fp32("before_birefnet_deform");
    std::call_once(bind_deform_once, bind_mlu_deform);
    mlu_deform(x, channels, height, width, offsets, mask, weight, bias, output_channels, kernel_size, out,
               gpu);
    verify_deform_fp32("after_birefnet_deform");
}

} // namespace trellis
