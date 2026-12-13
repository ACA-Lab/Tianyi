#include <ATen/ATen.h>
#include <aten/cnnl/cnnlHandle.h>
#include <cnnl.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

void check(cnnlStatus_t status, const char *operation) {
    if (status != CNNL_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + cnnlGetErrorString(status));
    }
}

template <class T, cnnlStatus_t (*Create)(T *), cnnlStatus_t (*Destroy)(T)> class Descriptor {
  public:
    Descriptor() { check(Create(&value_), "create CNNL descriptor"); }
    ~Descriptor() { Destroy(value_); }
    Descriptor(const Descriptor &) = delete;
    Descriptor &operator=(const Descriptor &) = delete;
    T get() const { return value_; }

  private:
    T value_ = nullptr;
};

using TensorDesc =
    Descriptor<cnnlTensorDescriptor_t, cnnlCreateTensorDescriptor, cnnlDestroyTensorDescriptor>;
using MatMulDesc =
    Descriptor<cnnlMatMulDescriptor_t, cnnlCreateMatMulDescriptor, cnnlDestroyMatMulDescriptor>;
using MatMulAlgo = Descriptor<cnnlMatMulAlgo_t, cnnlCreateMatMulAlgo, cnnlDestroyMatMulAlgo>;
using Heuristic = Descriptor<cnnlMatMulHeuristicResult_t, cnnlCreateMatMulHeuristicResult,
                             cnnlDestroyMatMulHeuristicResult>;

void set_matrix(const TensorDesc &desc, int64_t rows, int64_t cols, cnnlDataType_t dtype) {
    const int64_t dims[] = {rows, cols};
    check(cnnlSetTensorDescriptor_v2(desc.get(), CNNL_LAYOUT_ARRAY, dtype, 2, dims),
          "set CNNL matrix descriptor");
}

at::Tensor matmul_2d(const at::Tensor &input, const at::Tensor &weight, bool accumulate_f32) {
    const at::Tensor a = input.contiguous();
    const at::Tensor b = weight.contiguous();
    const at::Tensor result =
        at::empty({a.size(0), b.size(0)}, a.options().dtype(accumulate_f32 ? at::kFloat : at::kHalf));
    const cnnlDataType_t compute_type = accumulate_f32 ? CNNL_DTYPE_FLOAT : CNNL_DTYPE_HALF;
    TensorDesc a_desc;
    TensorDesc b_desc;
    TensorDesc result_desc;
    set_matrix(a_desc, a.size(0), a.size(1), CNNL_DTYPE_HALF);
    set_matrix(b_desc, b.size(0), b.size(1), CNNL_DTYPE_HALF);
    set_matrix(result_desc, result.size(0), result.size(1), compute_type);

    MatMulDesc matmul;
    // The pinned CNNL TRANSB attribute reads an int32; USE_BETA reads a bool.
    const int32_t transpose_weights = 1;
    const bool use_beta = false;
    check(cnnlSetMatMulDescAttr(matmul.get(), CNNL_MATMUL_DESC_COMPUTE_TYPE, &compute_type,
                                sizeof(compute_type)),
          "set CNNL accumulation dtype");
    check(cnnlSetMatMulDescAttr(matmul.get(), CNNL_MATMUL_DESC_TRANSB, &transpose_weights,
                                sizeof(transpose_weights)),
          "set CNNL weight transpose");
    check(cnnlSetMatMulDescAttr(matmul.get(), CNNL_MATMUL_USE_BETA, &use_beta, sizeof(use_beta)),
          "set CNNL beta policy");

    cnnlHandle_t handle = torch_mlu::getCurrentHandle(a.device().index());
    Heuristic result_heuristic;
    auto raw_heuristic = result_heuristic.get();
    int available = 0;
    check(cnnlGetMatMulAlgoHeuristic(handle, matmul.get(), a_desc.get(), b_desc.get(), result_desc.get(),
                                     result_desc.get(), nullptr, 1, &raw_heuristic, &available),
          "select CNNL FP16 matmul");
    if (available != 1) {
        throw std::runtime_error("CNNL returned no FP16-input matmul with the required accumulation dtype");
    }
    MatMulAlgo algorithm;
    size_t workspace_bytes = 0;
    check(cnnlGetMatMulHeuristicResult(result_heuristic.get(), algorithm.get(), &workspace_bytes),
          "read CNNL FP16 matmul workspace");
    const auto workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, a.options().dtype(at::kByte));
    // The pinned cnnlMatMul_v2 reads FP32 host coefficients for the HALF matmul path.
    const float alpha = 1.f;
    const float beta = 0.f;
    check(cnnlMatMul_v2(handle, matmul.get(), algorithm.get(), &alpha, a_desc.get(), a.data_ptr(),
                        b_desc.get(), b.data_ptr(), &beta, result_desc.get(), result.data_ptr(),
                        workspace_bytes ? workspace.data_ptr() : nullptr, workspace_bytes, result_desc.get(),
                        result.data_ptr()),
          "execute CNNL FP16 matmul");
    return result;
}

} // namespace

void trellis_mlu_mul_mat_f16(const at::Tensor &input, const at::Tensor &weight, at::Tensor &output,
                             bool accumulate_f32) {
    if (input.scalar_type() != at::kHalf || weight.scalar_type() != at::kHalf ||
        output.scalar_type() != at::kFloat || input.device() != weight.device() ||
        output.device() != input.device() || input.device().type() != c10::DeviceType::PrivateUse1 ||
        input.dim() != 4 || weight.dim() != 4 || output.dim() != 4 || input.size(0) != weight.size(0) ||
        input.size(1) != weight.size(1) || input.size(3) != weight.size(3)) {
        throw std::runtime_error("invalid GGML FP16 matrix or MLU device");
    }
    for (int64_t batch = 0; batch < input.size(0); ++batch) {
        for (int64_t plane = 0; plane < input.size(1); ++plane) {
            auto result = matmul_2d(input.select(0, batch).select(0, plane),
                                    weight.select(0, batch).select(0, plane), accumulate_f32);
            output.select(0, batch).select(0, plane).copy_(result);
        }
    }
}
