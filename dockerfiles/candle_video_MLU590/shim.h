#pragma once

#include <cstddef>
#include <cstdint>

#define M14_MAX_RANK 8

typedef struct M14ViewDesc {
  int32_t dtype;
  int32_t rank;
  uint64_t elem_count;
  uint64_t offset;
  uint64_t storage_elems;
  uint64_t dims[M14_MAX_RANK];
  uint64_t strides[M14_MAX_RANK];
} M14ViewDesc;

extern "C" {
int32_t m14_mlu_init();
int32_t m14_mlu_device_count();
int32_t m14_mlu_synchronize();
int32_t m14_descriptor_validate(const M14ViewDesc* desc, int32_t expected_dtype, int32_t for_write);
void* m14_tensor_from_cpu(int32_t dtype, const void* host, uint64_t elem_count);
void* m14_tensor_alloc(int32_t dtype, uint64_t elem_count);
int32_t m14_tensor_to_cpu(const void* tensor, const M14ViewDesc* desc, void* host, uint64_t bytes);
void* m14_tensor_clone_view(const void* tensor, const M14ViewDesc* desc);
int32_t m14_tensor_copy_strided(const void* src, const M14ViewDesc* src_desc, void* dst, uint64_t dst_offset);
int32_t m14_tensor_fill(void* tensor, const M14ViewDesc* desc, double value);
void* m14_tensor_to_dtype(const void* tensor, const M14ViewDesc* desc, int32_t target_dtype);
void* m14_tensor_affine(const void* tensor, const M14ViewDesc* desc, double mul, double add);
void* m14_tensor_binary(int32_t opcode, const void* left, const M14ViewDesc* left_desc, const void* right, const M14ViewDesc* right_desc);
void* m14_tensor_unary(int32_t opcode, const void* tensor, const M14ViewDesc* desc);
void* m14_tensor_compare(int32_t opcode, const void* left, const M14ViewDesc* left_desc, const void* right, const M14ViewDesc* right_desc);
void* m14_tensor_reduce(int32_t opcode, const void* tensor, const M14ViewDesc* desc, const int64_t* axes, int32_t axis_count);
void* m14_tensor_where(const void* condition, const M14ViewDesc* condition_desc, const void* on_true, const M14ViewDesc* true_desc, const void* on_false, const M14ViewDesc* false_desc);
void* m14_tensor_conv2d(
    const void* input,
    const M14ViewDesc* input_desc,
    const void* kernel,
    const M14ViewDesc* kernel_desc,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);
void* m14_tensor_avg_pool2d(
    const void* input,
    const M14ViewDesc* input_desc,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w);
void* m14_tensor_max_pool2d(
    const void* input,
    const M14ViewDesc* input_desc,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w);
void* m14_tensor_upsample_nearest1d(
    const void* input,
    const M14ViewDesc* input_desc,
    int64_t output_size);
void* m14_tensor_upsample_nearest2d(
    const void* input,
    const M14ViewDesc* input_desc,
    int64_t output_h,
    int64_t output_w);
void* m14_tensor_upsample_bilinear2d(
    const void* input,
    const M14ViewDesc* input_desc,
    int64_t output_h,
    int64_t output_w,
    int32_t align_corners,
    int32_t has_scale_h,
    double scale_h,
    int32_t has_scale_w,
    double scale_w);
void* m14_tensor_index_select(
    const void* input,
    const M14ViewDesc* input_desc,
    const void* indexes,
    const M14ViewDesc* indexes_desc,
    int64_t dim);
void* m14_tensor_gather(
    const void* input,
    const M14ViewDesc* input_desc,
    const void* indexes,
    const M14ViewDesc* indexes_desc,
    int64_t dim);
void* m14_matmul_bf16_f32_accum(const void* left, const M14ViewDesc* left_desc, const void* right, const M14ViewDesc* right_desc);
void* m14_flash_attention_bf16_no_mask(
    const void* q,
    const M14ViewDesc* q_desc,
    const void* k,
    const M14ViewDesc* k_desc,
    const void* v,
    const M14ViewDesc* v_desc,
    double softmax_scale);
void* m14_masked_cross_attention_f32(
    const void* q,
    const M14ViewDesc* q_desc,
    const void* k,
    const M14ViewDesc* k_desc,
    const void* v,
    const M14ViewDesc* v_desc,
    const void* mask,
    const M14ViewDesc* mask_desc,
    double softmax_scale);
void* m14_additive_attention_mask_f32(
    const void* mask,
    const M14ViewDesc* mask_desc,
    int64_t q_len,
    int64_t head_count);
void* m14_tensor_clone(const void* tensor);
void m14_tensor_free(void* tensor);
size_t m14_last_error(char* buffer, size_t capacity);
}
