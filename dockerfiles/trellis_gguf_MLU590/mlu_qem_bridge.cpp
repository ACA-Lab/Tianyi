#include <Python.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {

struct Decref {
    void operator()(PyObject *object) const { Py_XDECREF(object); }
};
using OwnedPyObject = std::unique_ptr<PyObject, Decref>;

class Gil {
  public:
    Gil() : state_(PyGILState_Ensure()) {}
    ~Gil() { PyGILState_Release(state_); }

  private:
    PyGILState_STATE state_;
};

bool initialize_python() {
    if (Py_IsInitialized()) {
        return true;
    }
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    PyStatus status =
        PyConfig_SetBytesString(&config, &config.program_name, "/torch/venv3/pytorch/bin/python");
    if (!PyStatus_Exception(status)) {
        status = Py_InitializeFromConfig(&config);
    }
    const bool ready = !PyStatus_Exception(status);
    PyConfig_Clear(&config);
    if (ready) {
        PyEval_SaveThread();
    }
    return ready;
}

bool python_error() {
    if (PyErr_Occurred()) {
        PyErr_Print();
    }
    return false;
}

} // namespace

namespace trellis {

bool decimate_qem_gpu(const std::vector<float> &in_vertices, int vertex_count,
                      const std::vector<int32_t> &in_faces, int face_count, int target,
                      std::vector<float> &out_vertices, std::vector<int32_t> &out_faces) {
    if (vertex_count <= 0 || face_count <= 0 || target <= 0 ||
        in_vertices.size() != size_t(vertex_count) * 3 || in_faces.size() != size_t(face_count) * 3 ||
        !initialize_python()) {
        return false;
    }
    Gil lock;
    OwnedPyObject module(PyImport_ImportModule("mesh_decimation"));
    if (!module) {
        return python_error();
    }
    OwnedPyObject function(PyObject_GetAttrString(module.get(), "run"));
    if (!function || !PyCallable_Check(function.get())) {
        return python_error();
    }
    OwnedPyObject vertices(PyBytes_FromStringAndSize(reinterpret_cast<const char *>(in_vertices.data()),
                                                     in_vertices.size() * sizeof(float)));
    OwnedPyObject faces(PyBytes_FromStringAndSize(reinterpret_cast<const char *>(in_faces.data()),
                                                  in_faces.size() * sizeof(int32_t)));
    OwnedPyObject budget(PyLong_FromLong(target));
    if (!vertices || !faces || !budget) {
        return python_error();
    }
    OwnedPyObject result(
        PyObject_CallFunctionObjArgs(function.get(), vertices.get(), faces.get(), budget.get(), nullptr));
    if (!result || !PyTuple_Check(result.get()) || PyTuple_Size(result.get()) != 2) {
        return python_error();
    }
    char *vertex_data = nullptr;
    char *face_data = nullptr;
    Py_ssize_t vertex_bytes = 0;
    Py_ssize_t face_bytes = 0;
    if (PyBytes_AsStringAndSize(PyTuple_GetItem(result.get(), 0), &vertex_data, &vertex_bytes) ||
        PyBytes_AsStringAndSize(PyTuple_GetItem(result.get(), 1), &face_data, &face_bytes) ||
        vertex_bytes <= 0 || face_bytes <= 0 || vertex_bytes % (3 * sizeof(float)) ||
        face_bytes % (3 * sizeof(int32_t))) {
        return python_error();
    }
    out_vertices.resize(vertex_bytes / sizeof(float));
    out_faces.resize(face_bytes / sizeof(int32_t));
    std::memcpy(out_vertices.data(), vertex_data, vertex_bytes);
    std::memcpy(out_faces.data(), face_data, face_bytes);
    return true;
}

} // namespace trellis
