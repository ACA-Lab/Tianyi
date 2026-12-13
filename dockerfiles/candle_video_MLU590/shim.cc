#include "shim.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceType.h>
#include <framework/hooks/MLUHooks.h>
#include <torch_mlu/mlu_api.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// TMO exports these C++ entry points without a public header.
namespace tmo {
namespace torch_api {

at::Tensor matmul(const at::Tensor& a,
                  const at::Tensor& b,
                  const c10::optional<at::Tensor>& bias,
                  const c10::optional<at::Tensor>& c,
                  const c10::optional<at::Tensor>& a_scale_tensor,
                  const c10::optional<at::Tensor>& b_scale_tensor,
                  const c10::optional<std::string>& dtype,
                  const c10::optional<c10::Dict<std::string, int64_t>>& tile_config,
                  const std::string& act_mode,
                  double alpha,
                  double beta,
                  bool fast_act,
                  bool approximate,
                  double a_scale,
                  double b_scale,
                  bool trans_a,
                  bool trans_b);

void flash_attention(const at::Tensor& q,
                     const at::Tensor& k,
                     const at::Tensor& v,
                     const at::Tensor& output,
                     const c10::optional<at::Tensor>& output_lse,
                     const c10::optional<at::Tensor>& cu_seq_lens_q,
                     const c10::optional<at::Tensor>& cu_seq_lens_kv,
                     const c10::optional<at::Tensor>& alibi_slope,
                     const c10::optional<at::Tensor>& attn_bias,
                     const c10::optional<at::Tensor>& q_quant_scale,
                     const c10::optional<at::Tensor>& k_quant_scale,
                     const c10::optional<at::Tensor>& v_quant_scale,
                     const c10::optional<at::Tensor>& out_quant_scale,
                     const c10::optional<at::Tensor>& block_tables,
                     const c10::SymInt max_seq_len_q,
                     const c10::SymInt max_seq_len_kv,
                     const double softmax_scale,
                     const bool is_causal,
                     const c10::SymInt window_size_left,
                     const c10::SymInt window_size_right,
                     const std::string& compute_dtype,
                     bool return_lse,
                     const c10::optional<at::Tensor>& q2k_block_idx,
                     const c10::optional<at::Tensor>& q2k_block_num,
                     const c10::optional<at::Tensor>& variable_block_sizes,
                     const c10::SymInt q_block_size,
                     const c10::SymInt k_block_size);

}  // namespace torch_api
}  // namespace tmo

namespace {

constexpr int32_t kOk = 0;
constexpr int32_t kRuntimeError = 1;
constexpr int32_t kInvalidDescriptor = 3;
constexpr int32_t kDTypeBf16 = 1;
constexpr int32_t kDTypeF32 = 2;
constexpr int32_t kDTypeU32 = 3;
constexpr int32_t kDTypeU8 = 4;

thread_local std::string g_last_error;
std::once_flag g_init_once;

struct M14Tensor {
  explicit M14Tensor(at::Tensor value) : value(std::move(value)) {}
  at::Tensor value;
};

at::ScalarType scalar_type_from_code(int32_t dtype) {
  switch (dtype) {
    case kDTypeBf16:
      return at::kBFloat16;
    case kDTypeF32:
      return at::kFloat;
    case kDTypeU32:
      return at::kUInt32;
    case kDTypeU8:
      return at::kByte;
    default:
      TORCH_CHECK(false, "unsupported M14 dtype code ", dtype);
  }
}

size_t dtype_size(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16:
      return 2;
    case at::kFloat:
    case at::kUInt32:
      return 4;
    case at::kByte:
      return 1;
    default:
      TORCH_CHECK(false, "unsupported M14 scalar type ", dtype);
  }
}

constexpr uint32_t kM14DTypeBf16 = 1;
constexpr uint32_t kM14DTypeF32 = 2;
constexpr uint32_t kM14DTypeU8 = 4;

const at::Tensor& checked_tensor(const void* tensor, const char* name) {
  TORCH_CHECK(tensor != nullptr, name, " tensor handle is null");
  return static_cast<const M14Tensor*>(tensor)->value;
}

struct DescMeta {
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t offset = 0;
  uint64_t elem_count = 0;
};

uint64_t checked_product(uint64_t a, uint64_t b, const char* name) {
  TORCH_CHECK(a == 0 || b <= std::numeric_limits<uint64_t>::max() / a,
              name, " element count overflow");
  return a * b;
}

uint64_t checked_add(uint64_t a, uint64_t b, const char* name) {
  TORCH_CHECK(b <= std::numeric_limits<uint64_t>::max() - a,
              name, " offset overflow");
  return a + b;
}

DescMeta validate_descriptor(const M14ViewDesc* desc,
                             uint32_t expected_dtype,
                             uint64_t storage_elems,
                             bool for_write) {
  TORCH_CHECK(desc != nullptr, "null tensor descriptor");
  TORCH_CHECK(desc->rank >= 0 && desc->rank <= M14_MAX_RANK,
              "descriptor rank out of range: ", desc->rank);
  TORCH_CHECK(desc->dtype == expected_dtype,
              "descriptor dtype mismatch: got ", desc->dtype,
              ", expected ", expected_dtype);
  TORCH_CHECK(desc->storage_elems == storage_elems,
              "descriptor storage size mismatch: got ", desc->storage_elems,
              ", expected ", storage_elems);

  uint64_t elem_count = 1;
  uint64_t max_index = desc->offset;
  for (int32_t i = 0; i < desc->rank; ++i) {
    const auto dim = desc->dims[i];
    const auto stride = desc->strides[i];
    TORCH_CHECK(dim > 0, "descriptor dimension must be positive");
    elem_count = checked_product(elem_count, dim, "descriptor");
    if (dim > 1) {
      if (stride > 0) {
        const auto span = checked_product(dim - 1, stride, "descriptor");
        max_index = checked_add(max_index, span, "descriptor");
      } else {
        TORCH_CHECK(!for_write,
                    "zero-stride broadcast aliases cannot be written");
      }
    }
  }
  TORCH_CHECK(elem_count == desc->elem_count,
              "descriptor elem_count mismatch: got ", desc->elem_count,
              ", product ", elem_count);
  if (elem_count != 0) {
    TORCH_CHECK(desc->offset < storage_elems,
                "descriptor offset is outside storage");
    TORCH_CHECK(max_index < storage_elems,
                "descriptor view exceeds storage: max ", max_index,
                ", storage ", storage_elems);
  }

  if (for_write && elem_count > 1) {
    std::vector<std::pair<uint64_t, uint64_t>> axes;
    for (int32_t i = 0; i < desc->rank; ++i) {
      if (desc->dims[i] > 1) {
        axes.emplace_back(desc->strides[i], desc->dims[i]);
      }
    }
    std::sort(axes.begin(), axes.end());
    uint64_t span = 0;
    for (const auto& [stride, dim] : axes) {
      TORCH_CHECK(stride > span,
                  "descriptor has internal overlap and cannot be written");
      span = checked_add(span, checked_product(dim - 1, stride, "descriptor"),
                         "descriptor");
    }
  }

  DescMeta meta;
  meta.sizes.resize(desc->rank);
  meta.strides.resize(desc->rank);
  for (int32_t i = 0; i < desc->rank; ++i) {
    meta.sizes[i] = static_cast<int64_t>(desc->dims[i]);
    meta.strides[i] = static_cast<int64_t>(desc->strides[i]);
  }
  meta.offset = static_cast<int64_t>(desc->offset);
  meta.elem_count = elem_count;
  return meta;
}

at::Tensor descriptor_view(const at::Tensor& base, const DescMeta& meta) {
  return base.as_strided(meta.sizes, meta.strides, meta.offset);
}

at::Tensor checked_view(const void* handle,
                        const M14ViewDesc* desc,
                        uint32_t expected_dtype,
                        const char* name,
                        bool for_write = false) {
  const auto& base = checked_tensor(handle, name);
  TORCH_CHECK(base.is_contiguous(), name, " backing storage must be contiguous");
  TORCH_CHECK(base.numel() >= 0, name, " backing storage has invalid size");
  const auto meta = validate_descriptor(
      desc,
      expected_dtype,
      static_cast<uint64_t>(base.numel()),
      for_write);
  return descriptor_view(base, meta);
}

at::Tensor flatten_view(const at::Tensor& tensor) {
  return tensor.contiguous().reshape({-1});
}

at::Device mlu_device() {
  return at::Device(c10::DeviceType::PrivateUse1, 0);
}

template <typename Fn>
int32_t guarded_status(Fn&& fn) {
  try {
    g_last_error.clear();
    fn();
    return kOk;
  } catch (const c10::Error& error) {
    g_last_error = error.what_without_backtrace();
    return kRuntimeError;
  } catch (const std::exception& error) {
    g_last_error = error.what();
    return kRuntimeError;
  } catch (...) {
    g_last_error = "unknown C++ exception";
    return kRuntimeError;
  }
}

template <typename Fn>
void* guarded_ptr(Fn&& fn) {
  try {
    g_last_error.clear();
    return fn();
  } catch (const c10::Error& error) {
    g_last_error = error.what_without_backtrace();
    return nullptr;
  } catch (const std::exception& error) {
    g_last_error = error.what();
    return nullptr;
  } catch (...) {
    g_last_error = "unknown C++ exception";
    return nullptr;
  }
}

void require_bf16(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.scalar_type() == at::kBFloat16,
              name, " must be BF16, got ", tensor.scalar_type());
}

void require_f32(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.scalar_type() == at::kFloat,
              name, " must be F32, got ", tensor.scalar_type());
}

// The TMO NT kernel takes physical [M,K] and [N,K] matrices. Keep its BF16
// settings and the standalone conformance ABI's physical layout contract.
at::Tensor bf16_matmul_nt(const at::Tensor& a, const at::Tensor& b) {
  auto output = tmo::torch_api::matmul(
      a, b, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
      std::nullopt, std::nullopt, "none", 1.0, 0.0, false, false,
      1.0, 1.0, false, true);
  require_bf16(output, "typed GEMM output");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == a.size(0) &&
                  output.size(1) == b.size(0),
              "typed GEMM output shape mismatch: got ", output.sizes(),
              ", expected [", a.size(0), ", ", b.size(0), "]");
  return output;
}

void require_close(double actual, double expected, const char* name) {
  const auto tolerance = 1.0e-7 * std::max(1.0, std::abs(expected));
  TORCH_CHECK(std::abs(actual - expected) <= tolerance,
              name, " mismatch: got ", actual, ", expected ", expected);
}

at::Tensor upload_from_host(int32_t dtype, const void* host, uint64_t elem_count) {
  const auto scalar_type = scalar_type_from_code(dtype);
  TORCH_CHECK(elem_count == 0 || host != nullptr, "source host pointer is null");
  auto options = at::TensorOptions().dtype(scalar_type).device(at::kCPU);
  auto cpu = at::empty({static_cast<int64_t>(elem_count)}, options);
  const auto bytes = elem_count * dtype_size(scalar_type);
  if (bytes != 0) {
    std::memcpy(cpu.data_ptr(), host, bytes);
  }
  return cpu.to(mlu_device());
}

}  // namespace

extern "C" {

int32_t m14_mlu_init() {
  return guarded_status([] {
    std::call_once(g_init_once, [] {
      c10::register_privateuse1_backend("mlu");
      if (!at::isPrivateUse1HooksRegistered()) {
        auto status = torch_mlu::register_hook();
        TORCH_CHECK(status == 0, "torch_mlu::register_hook returned ", status);
      }
    });
  });
}

int32_t m14_mlu_device_count() {
  int32_t count = 0;
  auto status = guarded_status([&] { count = torch::mlu::device_count(); });
  return status == kOk ? count : -status;
}

int32_t m14_mlu_synchronize() {
  return guarded_status([] { torch::mlu::synchronize(); });
}

int32_t m14_descriptor_validate(const M14ViewDesc* desc,
                                int32_t expected_dtype,
                                int32_t for_write) {
  return guarded_status([&] {
    validate_descriptor(
        desc,
        static_cast<uint32_t>(expected_dtype),
        desc == nullptr ? 0 : desc->storage_elems,
        for_write != 0);
  });
}

void* m14_tensor_from_cpu(int32_t dtype, const void* host, uint64_t elem_count) {
  return guarded_ptr([&] {
    return new M14Tensor(upload_from_host(dtype, host, elem_count));
  });
}

void* m14_tensor_alloc(int32_t dtype, uint64_t elem_count) {
  return guarded_ptr([&] {
    const auto scalar_type = scalar_type_from_code(dtype);
    auto options = at::TensorOptions().dtype(scalar_type).device(mlu_device());
    return new M14Tensor(at::empty({static_cast<int64_t>(elem_count)}, options));
  });
}

int32_t m14_tensor_to_cpu(const void* tensor,
                          const M14ViewDesc* desc,
                          void* host,
                          uint64_t bytes) {
  return guarded_status([&] {
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "readback");
    const auto expected = static_cast<uint64_t>(view.numel()) * dtype_size(view.scalar_type());
    TORCH_CHECK(bytes == expected, "readback byte count mismatch: got ", bytes,
                ", expected ", expected);
    TORCH_CHECK(expected == 0 || host != nullptr, "readback host pointer is null");
    torch::mlu::synchronize();
    auto cpu = view.to(at::kCPU).contiguous();
    if (expected != 0) {
      std::memcpy(host, cpu.data_ptr(), expected);
    }
  });
}

void* m14_tensor_clone_view(const void* tensor, const M14ViewDesc* desc) {
  return guarded_ptr([&] {
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "clone");
    return new M14Tensor(flatten_view(view));
  });
}

int32_t m14_tensor_copy_strided(const void* src,
                                const M14ViewDesc* src_desc,
                                void* dst,
                                uint64_t dst_offset) {
  return guarded_status([&] {
    const auto view = checked_view(src, src_desc, src_desc == nullptr ? 0 : src_desc->dtype, "copy source");
    auto& destination = *static_cast<M14Tensor*>(dst);
    TORCH_CHECK(destination.value.is_contiguous(), "copy destination must be contiguous");
    TORCH_CHECK(destination.value.scalar_type() == view.scalar_type(),
                "copy dtype mismatch");
    const auto count = static_cast<uint64_t>(view.numel());
    TORCH_CHECK(dst_offset <= static_cast<uint64_t>(destination.value.numel()),
                "copy destination offset exceeds storage");
    TORCH_CHECK(count <= static_cast<uint64_t>(destination.value.numel()) - dst_offset,
                "copy destination is too small");
    auto source = flatten_view(view);
    auto target = destination.value.narrow(
        0, static_cast<int64_t>(dst_offset), static_cast<int64_t>(count));
    target.copy_(source);
  });
}

int32_t m14_tensor_copy_views(const void* src,
                              const M14ViewDesc* src_desc,
                              void* dst,
                              const M14ViewDesc* dst_desc) {
  return guarded_status([&] {
    const auto source = checked_view(src, src_desc, src_desc == nullptr ? 0 : src_desc->dtype, "copy2d source");
    auto target = checked_view(dst, dst_desc, dst_desc == nullptr ? 0 : dst_desc->dtype, "copy2d target", true);
    TORCH_CHECK(source.scalar_type() == target.scalar_type() &&
                source.device() == target.device() && source.sizes() == target.sizes(),
                "copy2d source and target metadata differ");
    target.copy_(source);
  });
}

int32_t m14_tensor_fill(void* tensor, const M14ViewDesc* desc, double value) {
  return guarded_status([&] {
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "fill", true);
    view.fill_(value);
  });
}

void* m14_tensor_to_dtype(const void* tensor,
                          const M14ViewDesc* desc,
                          int32_t target_dtype) {
  return guarded_ptr([&] {
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "dtype conversion");
    const auto target = scalar_type_from_code(target_dtype);
    return new M14Tensor(flatten_view(view.to(target)));
  });
}

void* m14_tensor_affine(const void* tensor,
                        const M14ViewDesc* desc,
                        double mul,
                        double add) {
  return guarded_ptr([&] {
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "affine");
    TORCH_CHECK(view.scalar_type() == at::kBFloat16 || view.scalar_type() == at::kFloat,
                "affine supports BF16 and F32");
    at::Tensor output;
    if (view.scalar_type() == at::kBFloat16) {
      const auto mul_scalar = at::full({1}, mul, view.options());
      const auto add_scalar = at::full({1}, add, view.options());
      output = view.mul(mul_scalar).add(add_scalar);
    } else {
      output = view.mul(mul).add(add);
    }
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_binary(int32_t opcode,
                        const void* left,
                        const M14ViewDesc* left_desc,
                        const void* right,
                        const M14ViewDesc* right_desc) {
  return guarded_ptr([&] {
    const auto lhs = checked_view(left, left_desc, left_desc == nullptr ? 0 : left_desc->dtype, "binary left");
    const auto rhs = checked_view(right, right_desc, right_desc == nullptr ? 0 : right_desc->dtype, "binary right");
    TORCH_CHECK(lhs.scalar_type() == rhs.scalar_type(), "binary dtype mismatch");
    TORCH_CHECK(lhs.scalar_type() == at::kBFloat16 || lhs.scalar_type() == at::kFloat,
                "binary supports BF16 and F32");
    TORCH_CHECK(lhs.sizes() == rhs.sizes(), "binary layouts must already be broadcast to one shape");
    at::Tensor output;
    switch (opcode) {
      case 1: output = lhs.add(rhs); break;
      case 2: output = lhs.sub(rhs); break;
      case 3: output = lhs.mul(rhs); break;
      case 4: output = lhs.div(rhs); break;
      case 5: output = at::minimum(lhs, rhs); break;
      case 6: output = at::maximum(lhs, rhs); break;
      default: TORCH_CHECK(false, "unsupported binary opcode ", opcode);
    }
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_unary(int32_t opcode,
                       const void* tensor,
                       const M14ViewDesc* desc) {
  return guarded_ptr([&] {
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "unary");
    TORCH_CHECK(view.scalar_type() == at::kBFloat16 || view.scalar_type() == at::kFloat,
                "unary supports BF16 and F32");
    at::Tensor output;
    switch (opcode) {
      case 1: output = view.neg(); break;
      case 2: output = at::reciprocal(view); break;
      case 3: output = view.exp(); break;
      case 4: output = view.log(); break;
      case 5: output = view.sin(); break;
      case 6: output = view.cos(); break;
      case 7: output = view.tanh(); break;
      case 8: output = view.mul(view); break;
      case 9: output = view.sqrt(); break;
      case 10:
        output = view.scalar_type() == at::kBFloat16
                     ? at::silu(view.to(at::kFloat)).to(at::kBFloat16)
                     : at::silu(view);
        break;
      case 11: output = view.abs(); break;
      default: TORCH_CHECK(false, "unsupported unary opcode ", opcode);
    }
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_compare(int32_t opcode,
                         const void* left,
                         const M14ViewDesc* left_desc,
                         const void* right,
                         const M14ViewDesc* right_desc) {
  return guarded_ptr([&] {
    const auto lhs = checked_view(left, left_desc, left_desc == nullptr ? 0 : left_desc->dtype, "compare left");
    const auto rhs = checked_view(right, right_desc, right_desc == nullptr ? 0 : right_desc->dtype, "compare right");
    TORCH_CHECK(lhs.scalar_type() == rhs.scalar_type(), "compare dtype mismatch");
    TORCH_CHECK(lhs.sizes() == rhs.sizes(), "compare layouts must already be broadcast to one shape");
    at::Tensor output;
    switch (opcode) {
      case 1: output = lhs.eq(rhs); break;
      case 2: output = lhs.ne(rhs); break;
      case 3: output = lhs.lt(rhs); break;
      case 4: output = lhs.le(rhs); break;
      case 5: output = lhs.gt(rhs); break;
      case 6: output = lhs.ge(rhs); break;
      default: TORCH_CHECK(false, "unsupported compare opcode ", opcode);
    }
    return new M14Tensor(flatten_view(output.to(at::kByte)));
  });
}

void* m14_tensor_reduce(int32_t opcode,
                        const void* tensor,
                        const M14ViewDesc* desc,
                        const int64_t* axes,
                        int32_t axis_count) {
  return guarded_ptr([&] {
    TORCH_CHECK(axes != nullptr && axis_count > 0, "reduction axes are empty");
    const auto view = checked_view(tensor, desc, desc == nullptr ? 0 : desc->dtype, "reduce");
    TORCH_CHECK(view.scalar_type() == at::kBFloat16 || view.scalar_type() == at::kFloat,
                "reduce supports BF16 and F32");
    const std::vector<int64_t> dims(axes, axes + axis_count);
    at::Tensor output;
    switch (opcode) {
      case 1:
        if (view.scalar_type() == at::kBFloat16) {
          output = view.to(at::kFloat).sum(dims, false).to(at::kBFloat16);
        } else {
          output = view.sum(dims, false);
        }
        break;
      case 2: output = at::amin(view, dims, false); break;
      case 3: output = at::amax(view, dims, false); break;
      case 4:
        TORCH_CHECK(axis_count == 1, "argmin supports one axis");
        output = view.argmin(dims[0], false).to(at::kUInt32);
        break;
      case 5:
        TORCH_CHECK(axis_count == 1, "argmax supports one axis");
        output = view.argmax(dims[0], false).to(at::kUInt32);
        break;
      default: TORCH_CHECK(false, "unsupported reduce opcode ", opcode);
    }
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_where(const void* condition,
                       const M14ViewDesc* condition_desc,
                       const void* on_true,
                       const M14ViewDesc* true_desc,
                       const void* on_false,
                       const M14ViewDesc* false_desc) {
  return guarded_ptr([&] {
    const auto cond = checked_view(condition, condition_desc, kM14DTypeU8, "where condition");
    const auto lhs = checked_view(on_true, true_desc, true_desc == nullptr ? 0 : true_desc->dtype, "where true");
    const auto rhs = checked_view(on_false, false_desc, false_desc == nullptr ? 0 : false_desc->dtype, "where false");
    TORCH_CHECK(lhs.scalar_type() == rhs.scalar_type(), "where value dtype mismatch");
    TORCH_CHECK(cond.sizes() == lhs.sizes() && lhs.sizes() == rhs.sizes(),
                "where layouts must already be broadcast to one shape");
    return new M14Tensor(flatten_view(at::where(cond.ne(0), lhs, rhs)));
  });
}

void* m14_tensor_conv2d(const void* input_handle,
                        const M14ViewDesc* input_desc,
                        const void* kernel_handle,
                        const M14ViewDesc* kernel_desc,
                        int64_t stride_h,
                        int64_t stride_w,
                        int64_t padding_h,
                        int64_t padding_w,
                        int64_t dilation_h,
                        int64_t dilation_w,
                        int64_t groups) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "conv2d input");
    const auto kernel = checked_view(
        kernel_handle, kernel_desc,
        kernel_desc == nullptr ? 0 : kernel_desc->dtype, "conv2d kernel");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "conv2d supports BF16 and F32 only");
    TORCH_CHECK(input.scalar_type() == kernel.scalar_type(),
                "conv2d input and kernel dtype mismatch");
    TORCH_CHECK(input.dim() == 4 && kernel.dim() == 4,
                "conv2d requires rank-4 NCHW input and OIHW kernel");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                    padding_h >= 0 && padding_w >= 0 &&
                    dilation_h > 0 && dilation_w > 0 && groups > 0,
                "conv2d parameters are out of range");
    TORCH_CHECK(input.size(1) % groups == 0 &&
                    kernel.size(0) % groups == 0 &&
                    kernel.size(1) == input.size(1) / groups,
                "conv2d channel/group contract mismatch");
    auto output = at::conv2d(
        input,
        kernel.contiguous(),
        c10::nullopt,
        {stride_h, stride_w},
        {padding_h, padding_w},
        {dilation_h, dilation_w},
        groups);
    TORCH_CHECK(output.scalar_type() == input.scalar_type() && output.dim() == 4,
                "conv2d output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_avg_pool2d(const void* input_handle,
                            const M14ViewDesc* input_desc,
                            int64_t kernel_h,
                            int64_t kernel_w,
                            int64_t stride_h,
                            int64_t stride_w) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "avg_pool2d input");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "avg_pool2d supports BF16 and F32 only");
    TORCH_CHECK(input.dim() == 4, "avg_pool2d requires rank-4 NCHW input");
    TORCH_CHECK(kernel_h > 0 && kernel_w > 0 && stride_h > 0 && stride_w > 0,
                "avg_pool2d parameters must be positive");
    TORCH_CHECK(input.size(2) >= kernel_h && input.size(3) >= kernel_w,
                "avg_pool2d kernel exceeds input shape");
    auto output = at::avg_pool2d(
        input, {kernel_h, kernel_w}, {stride_h, stride_w});
    TORCH_CHECK(output.scalar_type() == input.scalar_type() && output.dim() == 4,
                "avg_pool2d output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_max_pool2d(const void* input_handle,
                            const M14ViewDesc* input_desc,
                            int64_t kernel_h,
                            int64_t kernel_w,
                            int64_t stride_h,
                            int64_t stride_w) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "max_pool2d input");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "max_pool2d supports BF16 and F32 only");
    TORCH_CHECK(input.dim() == 4, "max_pool2d requires rank-4 NCHW input");
    TORCH_CHECK(kernel_h > 0 && kernel_w > 0 && stride_h > 0 && stride_w > 0,
                "max_pool2d parameters must be positive");
    TORCH_CHECK(input.size(2) >= kernel_h && input.size(3) >= kernel_w,
                "max_pool2d kernel exceeds input shape");
    auto output = at::max_pool2d(
        input, {kernel_h, kernel_w}, {stride_h, stride_w});
    TORCH_CHECK(output.scalar_type() == input.scalar_type() && output.dim() == 4,
                "max_pool2d output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_upsample_nearest1d(const void* input_handle,
                                    const M14ViewDesc* input_desc,
                                    int64_t output_size) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "upsample_nearest1d input");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "upsample_nearest1d supports BF16 and F32 only");
    TORCH_CHECK(input.dim() == 3 && output_size > 0,
                "upsample_nearest1d requires rank-3 input and positive output size");
    auto output = at::upsample_nearest1d(input, {output_size});
    TORCH_CHECK(output.scalar_type() == input.scalar_type() && output.dim() == 3,
                "upsample_nearest1d output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_upsample_nearest2d(const void* input_handle,
                                    const M14ViewDesc* input_desc,
                                    int64_t output_h,
                                    int64_t output_w) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "upsample_nearest2d input");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "upsample_nearest2d supports BF16 and F32 only");
    TORCH_CHECK(input.dim() == 4 && output_h > 0 && output_w > 0,
                "upsample_nearest2d requires rank-4 input and positive output shape");
    auto output = at::upsample_nearest2d(input, {output_h, output_w});
    TORCH_CHECK(output.scalar_type() == input.scalar_type() && output.dim() == 4,
                "upsample_nearest2d output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_upsample_bilinear2d(const void* input_handle,
                                     const M14ViewDesc* input_desc,
                                     int64_t output_h,
                                     int64_t output_w,
                                     int32_t align_corners,
                                     int32_t has_scale_h,
                                     double scale_h,
                                     int32_t has_scale_w,
                                     double scale_w) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "upsample_bilinear2d input");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "upsample_bilinear2d supports BF16 and F32 only");
    TORCH_CHECK(input.dim() == 4 && output_h > 0 && output_w > 0,
                "upsample_bilinear2d requires rank-4 input and positive output shape");
    const c10::optional<double> scale_h_opt =
        has_scale_h ? c10::optional<double>(scale_h) : c10::nullopt;
    const c10::optional<double> scale_w_opt =
        has_scale_w ? c10::optional<double>(scale_w) : c10::nullopt;
    auto output = at::upsample_bilinear2d(
        input, {output_h, output_w}, align_corners != 0,
        scale_h_opt, scale_w_opt);
    TORCH_CHECK(output.scalar_type() == input.scalar_type() && output.dim() == 4,
                "upsample_bilinear2d output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_index_select(const void* input_handle,
                              const M14ViewDesc* input_desc,
                              const void* indexes_handle,
                              const M14ViewDesc* indexes_desc,
                              int64_t dim) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "index_select input");
    const auto indexes = checked_view(
        indexes_handle, indexes_desc,
        indexes_desc == nullptr ? 0 : indexes_desc->dtype, "index_select indexes");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "index_select supports BF16 and F32 values only");
    TORCH_CHECK(indexes.scalar_type() == at::kUInt32,
                "index_select requires U32 indexes");
    TORCH_CHECK(indexes.dim() == 1 && dim >= 0 && dim < input.dim(),
                "index_select requires rank-1 indexes and a valid dimension");
    auto output = at::index_select(
        input, dim, indexes.contiguous().to(at::kLong));
    TORCH_CHECK(output.scalar_type() == input.scalar_type(),
                "index_select output dtype mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_gather(const void* input_handle,
                        const M14ViewDesc* input_desc,
                        const void* indexes_handle,
                        const M14ViewDesc* indexes_desc,
                        int64_t dim) {
  return guarded_ptr([&] {
    const auto input = checked_view(
        input_handle, input_desc, input_desc == nullptr ? 0 : input_desc->dtype,
        "gather input");
    const auto indexes = checked_view(
        indexes_handle, indexes_desc,
        indexes_desc == nullptr ? 0 : indexes_desc->dtype, "gather indexes");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "gather supports BF16 and F32 values only");
    TORCH_CHECK(indexes.scalar_type() == at::kUInt32,
                "gather requires U32 indexes");
    TORCH_CHECK(dim >= 0 && dim < input.dim() && indexes.dim() == input.dim(),
                "gather requires equal ranks and a valid dimension");
    for (int64_t axis = 0; axis < input.dim(); ++axis) {
      if (axis != dim) {
        TORCH_CHECK(indexes.size(axis) == input.size(axis),
                    "gather index shape mismatch on axis ", axis);
      }
    }
    auto output = at::gather(input, dim, indexes.contiguous().to(at::kLong));
    TORCH_CHECK(output.scalar_type() == input.scalar_type() &&
                    output.sizes() == indexes.sizes(),
                "gather output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_matmul_bf16_f32_accum(const void* left,
                                const M14ViewDesc* left_desc,
                                const void* right,
                                const M14ViewDesc* right_desc) {
  return guarded_ptr([&] {
    const auto a = checked_view(left, left_desc, kM14DTypeBf16, "left").contiguous();
    const auto b = checked_view(right, right_desc, kM14DTypeBf16, "right").contiguous();
    require_bf16(a, "left");
    require_bf16(b, "right");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "typed GEMM requires rank-2 inputs");
    TORCH_CHECK(a.size(1) == b.size(1), "typed GEMM reduction dimensions differ");
    return new M14Tensor(flatten_view(bf16_matmul_nt(a, b)));
  });
}

void* m14_candle_matmul_bf16_f32_accum(const void* left,
                                      const M14ViewDesc* left_desc,
                                      const void* right,
                                      const M14ViewDesc* right_desc,
                                      int64_t batch,
                                      int64_t rows,
                                      int64_t columns,
                                      int64_t reduction) {
  return guarded_ptr([&] {
    const auto a = checked_view(left, left_desc, kM14DTypeBf16, "Candle GEMM lhs");
    const auto b = checked_view(right, right_desc, kM14DTypeBf16, "Candle GEMM rhs");
    require_bf16(a, "Candle GEMM lhs");
    require_bf16(b, "Candle GEMM rhs");
    TORCH_CHECK(a.device() == b.device(), "Candle GEMM inputs must share a device");
    TORCH_CHECK(batch > 0 && rows > 0 && columns > 0 && reduction > 0,
                "Candle GEMM requires positive bmnk");
    TORCH_CHECK(a.dim() >= 2 && a.dim() == b.dim() &&
                    a.size(-2) == rows && a.size(-1) == reduction &&
                    b.size(-2) == reduction && b.size(-1) == columns &&
                    a.numel() / rows / reduction == batch &&
                    b.numel() / reduction / columns == batch,
                "Candle GEMM bmnk=[", batch, ", ", rows, ", ", columns, ", ", reduction,
                "] disagrees with lhs ", a.sizes(), " and rhs ", b.sizes());

    if (batch == 1) {
      const auto lhs = a.reshape({rows, reduction}).contiguous();
      const auto rhs = b.reshape({reduction, columns}).transpose(0, 1).contiguous();
      return new M14Tensor(flatten_view(bf16_matmul_nt(lhs, rhs)));
    }

    // Candle pairs batches by flattened leading-axis order. Reshape retains that
    // order even for a strided or expanded input. Pack only the matrix passed to
    // each TMO call, and keep accumulation within the existing kernel.
    const auto lhs = a.reshape({batch, rows, reduction});
    const auto rhs = b.reshape({batch, reduction, columns});
    auto output = at::empty({batch, rows, columns}, a.options());
    for (int64_t index = 0; index < batch; ++index) {
      const auto lhs_matrix = lhs.select(0, index).contiguous();
      const auto rhs_matrix = rhs.select(0, index).transpose(0, 1).contiguous();
      output.select(0, index).copy_(bf16_matmul_nt(lhs_matrix, rhs_matrix));
    }
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_flash_attention_bf16_no_mask(const void* q_handle,
                                       const M14ViewDesc* q_desc,
                                       const void* k_handle,
                                       const M14ViewDesc* k_desc,
                                       const void* v_handle,
                                       const M14ViewDesc* v_desc,
                                       double softmax_scale) {
  return guarded_ptr([&] {
    const auto q = checked_view(q_handle, q_desc, kM14DTypeBf16, "q");
    const auto k = checked_view(k_handle, k_desc, kM14DTypeBf16, "k");
    const auto v = checked_view(v_handle, v_desc, kM14DTypeBf16, "v");
    require_bf16(q, "q");
    require_bf16(k, "k");
    require_bf16(v, "v");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "BF16 self-attention requires [B,S,H,D] rank-4 tensors");
    TORCH_CHECK(q.size(3) == 64,
                "BF16 self-attention head dimension must be 64");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(),
                "BF16 self-attention q/k/v shapes differ");
    require_close(softmax_scale, 0.125, "softmax_scale");

    auto q_contiguous = q.contiguous();
    auto k_contiguous = k.contiguous();
    auto v_contiguous = v.contiguous();
    auto output = at::empty(q_contiguous.sizes(), q_contiguous.options());
    tmo::torch_api::flash_attention(
        q_contiguous, k_contiguous, v_contiguous, output,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
        -1, -1, softmax_scale, false, -1, -1, "float", false,
        c10::nullopt, c10::nullopt, c10::nullopt, -1, -1);
    TORCH_CHECK(output.scalar_type() == at::kBFloat16 &&
                    output.sizes() == q_contiguous.sizes(),
                "BF16 self-attention output contract mismatch");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_masked_cross_attention_f32(const void* q_handle,
                                     const M14ViewDesc* q_desc,
                                     const void* k_handle,
                                     const M14ViewDesc* k_desc,
                                     const void* v_handle,
                                     const M14ViewDesc* v_desc,
                                     const void* mask_handle,
                                     const M14ViewDesc* mask_desc,
                                     double softmax_scale) {
  return guarded_ptr([&] {
    const auto q = checked_view(q_handle, q_desc, kM14DTypeBf16, "q");
    const auto k = checked_view(k_handle, k_desc, kM14DTypeBf16, "k");
    const auto v = checked_view(v_handle, v_desc, kM14DTypeBf16, "v");
    const auto mask = checked_view(mask_handle, mask_desc, kM14DTypeF32, "mask");
    require_bf16(q, "q");
    require_bf16(k, "k");
    require_bf16(v, "v");
    require_f32(mask, "mask");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && mask.dim() == 4,
                "masked cross-attention requires rank-4 tensors");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0) &&
                    q.size(1) == k.size(1) && q.size(1) == v.size(1) &&
                    q.size(3) == 64 && k.size(3) == 64 && k.sizes() == v.sizes(),
                "masked cross-attention q/k/v shape mismatch");
    TORCH_CHECK(mask.size(0) == q.size(0) &&
                    (mask.size(1) == 1 || mask.size(1) == q.size(1)) &&
                    (mask.size(2) == 1 || mask.size(2) == q.size(2)) &&
                    mask.size(3) == k.size(2),
                "masked cross-attention F32 mask is not broadcast-compatible");

    auto q_f32 = q.contiguous().to(at::kFloat);
    auto k_f32 = k.contiguous().to(at::kFloat);
    auto v_f32 = v.contiguous().to(at::kFloat);
    auto mask_f32 = mask.contiguous();
    auto scores = at::matmul(q_f32, k_f32.transpose(-1, -2)).mul(softmax_scale);
    auto probabilities = at::softmax(scores.add(mask_f32), -1);
    auto output = at::matmul(probabilities, v_f32).to(at::kBFloat16);
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_additive_attention_mask_f32(const void* mask_handle,
                                      const M14ViewDesc* mask_desc,
                                      int64_t q_len,
                                      int64_t head_count) {
  return guarded_ptr([&] {
    const auto mask = checked_view(mask_handle, mask_desc, mask_desc == nullptr ? 0 : mask_desc->dtype, "mask");
    TORCH_CHECK(mask.scalar_type() == at::kBFloat16 || mask.scalar_type() == at::kFloat,
                "attention mask must be BF16 or F32");
    TORCH_CHECK(q_len > 0 && head_count > 0,
                "attention mask q_len/head_count must be positive");
    auto mask_f32 = mask.contiguous().to(at::kFloat);
    at::Tensor expanded;
    if (mask.dim() == 2) {
      const auto batch = mask.size(0);
      const auto key_len = mask.size(1);
      expanded = mask_f32.neg().add(1.0).mul(-10000.0)
                     .reshape({batch, 1, 1, key_len})
                     .expand({batch, head_count, q_len, key_len});
    } else if (mask.dim() == 3) {
      TORCH_CHECK(mask.size(1) == 1, "rank-3 attention mask must have singleton axis 1");
      expanded = mask_f32.reshape({mask.size(0), 1, 1, mask.size(2)})
                     .expand({mask.size(0), head_count, q_len, mask.size(2)});
    } else if (mask.dim() == 4) {
      expanded = mask_f32;
    } else {
      TORCH_CHECK(false, "attention mask rank must be 2, 3, or 4");
    }
    auto output = expanded.contiguous();
    TORCH_CHECK(output.scalar_type() == at::kFloat && output.dim() == 4,
                "additive attention mask must produce F32 rank-4 output");
    return new M14Tensor(flatten_view(output));
  });
}

void* m14_tensor_clone(const void* tensor) {
  return guarded_ptr([&] {
    const auto& source = checked_tensor(tensor, "source");
    return new M14Tensor(source.clone());
  });
}

void m14_tensor_free(void* tensor) {
  delete static_cast<M14Tensor*>(tensor);
}

size_t m14_last_error(char* buffer, size_t capacity) {
  if (buffer == nullptr || capacity == 0) {
    return g_last_error.size();
  }
  const auto length = std::min(capacity - 1, g_last_error.size());
  std::memcpy(buffer, g_last_error.data(), length);
  buffer[length] = '\0';
  return length;
}

}  // extern "C"
