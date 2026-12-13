use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BackpropOp, BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{
    CpuStorage, DType, DeviceLocation, Layout, Result, Shape, Storage, Tensor,
};
use half::bf16;
use std::ffi::{c_char, c_void, CStr};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

const M14_OK: i32 = 0;
const M14_MAX_RANK: usize = 8;
const M14_DTYPE_BF16: i32 = 1;
const M14_DTYPE_F32: i32 = 2;
const M14_DTYPE_U32: i32 = 3;
const M14_DTYPE_U8: i32 = 4;

#[repr(C)]
#[derive(Debug, Clone)]
struct M14ViewDesc {
    dtype: i32,
    rank: i32,
    elem_count: u64,
    offset: u64,
    storage_elems: u64,
    dims: [u64; M14_MAX_RANK],
    strides: [u64; M14_MAX_RANK],
}

extern "C" {
    fn m14_mlu_init() -> i32;
    fn m14_mlu_device_count() -> i32;
    fn m14_mlu_synchronize() -> i32;
    fn m14_descriptor_validate(
        desc: *const M14ViewDesc,
        expected_dtype: i32,
        for_write: i32,
    ) -> i32;
    fn m14_tensor_from_cpu(dtype: i32, host: *const c_void, elem_count: u64) -> *mut c_void;
    fn m14_tensor_alloc(dtype: i32, elem_count: u64) -> *mut c_void;
    fn m14_tensor_to_cpu(
        tensor: *const c_void,
        desc: *const M14ViewDesc,
        host: *mut c_void,
        bytes: u64,
    ) -> i32;
    fn m14_tensor_clone_view(
        tensor: *const c_void,
        desc: *const M14ViewDesc,
    ) -> *mut c_void;
    fn m14_tensor_copy_strided(
        src: *const c_void,
        src_desc: *const M14ViewDesc,
        dst: *mut c_void,
        dst_offset: u64,
    ) -> i32;
    fn m14_tensor_copy_views(
        src: *const c_void,
        src_desc: *const M14ViewDesc,
        dst: *mut c_void,
        dst_desc: *const M14ViewDesc,
    ) -> i32;
    fn m14_tensor_fill(
        tensor: *mut c_void,
        desc: *const M14ViewDesc,
        value: f64,
    ) -> i32;
    fn m14_tensor_to_dtype(
        tensor: *const c_void,
        desc: *const M14ViewDesc,
        target_dtype: i32,
    ) -> *mut c_void;
    fn m14_tensor_affine(
        tensor: *const c_void,
        desc: *const M14ViewDesc,
        mul: f64,
        add: f64,
    ) -> *mut c_void;
    fn m14_tensor_binary(
        opcode: i32,
        left: *const c_void,
        left_desc: *const M14ViewDesc,
        right: *const c_void,
        right_desc: *const M14ViewDesc,
    ) -> *mut c_void;
    fn m14_tensor_unary(
        opcode: i32,
        tensor: *const c_void,
        desc: *const M14ViewDesc,
    ) -> *mut c_void;
    fn m14_tensor_compare(
        opcode: i32,
        left: *const c_void,
        left_desc: *const M14ViewDesc,
        right: *const c_void,
        right_desc: *const M14ViewDesc,
    ) -> *mut c_void;
    fn m14_tensor_reduce(
        opcode: i32,
        tensor: *const c_void,
        desc: *const M14ViewDesc,
        axes: *const i64,
        axis_count: i32,
    ) -> *mut c_void;
    fn m14_tensor_where(
        condition: *const c_void,
        condition_desc: *const M14ViewDesc,
        on_true: *const c_void,
        true_desc: *const M14ViewDesc,
        on_false: *const c_void,
        false_desc: *const M14ViewDesc,
    ) -> *mut c_void;
    fn m14_tensor_conv2d(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        kernel: *const c_void,
        kernel_desc: *const M14ViewDesc,
        stride_h: i64,
        stride_w: i64,
        padding_h: i64,
        padding_w: i64,
        dilation_h: i64,
        dilation_w: i64,
        groups: i64,
    ) -> *mut c_void;
    fn m14_tensor_avg_pool2d(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        kernel_h: i64,
        kernel_w: i64,
        stride_h: i64,
        stride_w: i64,
    ) -> *mut c_void;
    fn m14_tensor_max_pool2d(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        kernel_h: i64,
        kernel_w: i64,
        stride_h: i64,
        stride_w: i64,
    ) -> *mut c_void;
    fn m14_tensor_upsample_nearest1d(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        output_size: i64,
    ) -> *mut c_void;
    fn m14_tensor_upsample_nearest2d(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        output_h: i64,
        output_w: i64,
    ) -> *mut c_void;
    fn m14_tensor_upsample_bilinear2d(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        output_h: i64,
        output_w: i64,
        align_corners: i32,
        has_scale_h: i32,
        scale_h: f64,
        has_scale_w: i32,
        scale_w: f64,
    ) -> *mut c_void;
    fn m14_tensor_index_select(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        indexes: *const c_void,
        indexes_desc: *const M14ViewDesc,
        dim: i64,
    ) -> *mut c_void;
    fn m14_tensor_gather(
        input: *const c_void,
        input_desc: *const M14ViewDesc,
        indexes: *const c_void,
        indexes_desc: *const M14ViewDesc,
        dim: i64,
    ) -> *mut c_void;
    fn m14_candle_matmul_bf16_f32_accum(
        left: *const c_void,
        left_desc: *const M14ViewDesc,
        right: *const c_void,
        right_desc: *const M14ViewDesc,
        batch: i64,
        rows: i64,
        columns: i64,
        reduction: i64,
    ) -> *mut c_void;
    fn m14_flash_attention_bf16_no_mask(
        q: *const c_void,
        q_desc: *const M14ViewDesc,
        k: *const c_void,
        k_desc: *const M14ViewDesc,
        v: *const c_void,
        v_desc: *const M14ViewDesc,
        softmax_scale: f64,
    ) -> *mut c_void;
    fn m14_masked_cross_attention_f32(
        q: *const c_void,
        q_desc: *const M14ViewDesc,
        k: *const c_void,
        k_desc: *const M14ViewDesc,
        v: *const c_void,
        v_desc: *const M14ViewDesc,
        mask: *const c_void,
        mask_desc: *const M14ViewDesc,
        softmax_scale: f64,
    ) -> *mut c_void;
    fn m14_additive_attention_mask_f32(
        mask: *const c_void,
        mask_desc: *const M14ViewDesc,
        q_len: i64,
        head_count: i64,
    ) -> *mut c_void;
    fn m14_tensor_free(tensor: *mut c_void);
    fn m14_last_error(buffer: *mut c_char, capacity: usize) -> usize;
}

fn last_error() -> String {
    let mut buffer = vec![0i8; 1024];
    let size = unsafe { m14_last_error(buffer.as_mut_ptr(), buffer.len()) };
    if size == 0 {
        return "unknown MLU backend error".to_string();
    }
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn check(code: i32, op: &str) -> Result<()> {
    if code == M14_OK {
        Ok(())
    } else {
        crate::bail!("MLU {op} failed: {}", last_error())
    }
}

fn unsupported(op: &str) -> crate::Error {
    crate::Error::Msg(format!(
        "MLU does not implement {op}"
    ))
    .bt()
}

fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::BF16 => Ok(M14_DTYPE_BF16),
        DType::F32 => Ok(M14_DTYPE_F32),
        DType::U32 => Ok(M14_DTYPE_U32),
        DType::U8 => Ok(M14_DTYPE_U8),
        other => crate::bail!("MLU storage does not support dtype {other:?}"),
    }
}

fn binary_opcode(name: &str) -> Result<i32> {
    match name {
        "badd" => Ok(1),
        "bsub" => Ok(2),
        "bmul" => Ok(3),
        "bdiv" => Ok(4),
        "bminimum" => Ok(5),
        "bmaximum" => Ok(6),
        other => crate::bail!("unsupported MLU binary op {other}"),
    }
}

fn unary_opcode(name: &str) -> Result<i32> {
    match name {
        "uneg" => Ok(1),
        "urecip" => Ok(2),
        "uexp" => Ok(3),
        "ulog" => Ok(4),
        "usin" => Ok(5),
        "ucos" => Ok(6),
        "utanh" => Ok(7),
        "usqr" => Ok(8),
        "usqrt" => Ok(9),
        "usilu" => Ok(10),
        "uabs" => Ok(11),
        other => crate::bail!("unsupported MLU unary op {other}"),
    }
}

fn reduce_opcode(op: ReduceOp) -> i32 {
    match op {
        ReduceOp::Sum => 1,
        ReduceOp::Min => 2,
        ReduceOp::Max => 3,
        ReduceOp::ArgMin => 4,
        ReduceOp::ArgMax => 5,
    }
}

fn compare_opcode(op: CmpOp) -> i32 {
    match op {
        CmpOp::Eq => 1,
        CmpOp::Ne => 2,
        CmpOp::Lt => 3,
        CmpOp::Le => 4,
        CmpOp::Gt => 5,
        CmpOp::Ge => 6,
    }
}

/// BF16 self-attention on unmasked [B, S, H, D] tensors with FP32 softmax.
pub fn flash_attention_bf16_no_mask(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
) -> Result<Tensor> {
    require_bf16_contiguous(q, "self-attention q")?;
    require_bf16_contiguous(k, "self-attention k")?;
    require_bf16_contiguous(v, "self-attention v")?;
    if q.dims() != [1, 4992, 32, 64] || k.dims() != q.dims() || v.dims() != q.dims() {
        crate::bail!(
            "MLU self-attention requires identical [1,4992,32,64] q/k/v tensors"
        )
    }
    if (softmax_scale - 0.125).abs() > 1.0e-7 {
        crate::bail!("MLU self-attention requires softmax scale 0.125, got {softmax_scale}")
    }

    let q_storage = mlu_storage(q, "self-attention q")?;
    let k_storage = mlu_storage(k, "self-attention k")?;
    let v_storage = mlu_storage(v, "self-attention v")?;
    let q_desc = q_storage.descriptor(q.layout())?;
    let k_desc = k_storage.descriptor(k.layout())?;
    let v_desc = v_storage.descriptor(v.layout())?;
    let raw = unsafe {
        m14_flash_attention_bf16_no_mask(
            q_storage.raw_ptr(),
            &q_desc,
            k_storage.raw_ptr(),
            &k_desc,
            v_storage.raw_ptr(),
            &v_desc,
            softmax_scale as f64,
        )
    };
    let output = MluStorage::from_raw(raw, q_storage.device.clone(), DType::BF16, q.elem_count())?;
    Ok(Tensor::from_storage(
        Storage::Mlu(output),
        q.shape().clone(),
        BackpropOp::none(),
        false,
    ))
}

/// Exact masked cross-attention route. Q/K/V remain BF16 at the model
/// boundary; the QK product, scale, additive mask, softmax and PV product are
/// all computed in F32. The result is rounded back to BF16 only at the end.
pub fn masked_cross_attention_f32(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &Tensor,
    softmax_scale: f32,
) -> Result<Tensor> {
    require_bf16_contiguous(q, "cross-attention q")?;
    require_bf16_contiguous(k, "cross-attention k")?;
    require_bf16_contiguous(v, "cross-attention v")?;
    if mask.dtype() != DType::F32 || !mask.is_contiguous() {
        crate::bail!("MLU cross-attention mask must be contiguous F32")
    }
    let (batch, heads, q_len, head_dim) = q.dims4()?;
    let (k_batch, k_heads, k_len, k_head_dim) = k.dims4()?;
    if v.dims() != k.dims()
        || batch != k_batch
        || heads != k_heads
        || head_dim != 64
        || k_head_dim != 64
    {
        crate::bail!("MLU cross-attention q/k/v shapes are incompatible")
    }
    let (mask_batch, mask_heads, mask_q_len, mask_k_len) = mask.dims4()?;
    if mask_batch != batch
        || (mask_heads != 1 && mask_heads != heads)
        || (mask_q_len != 1 && mask_q_len != q_len)
        || mask_k_len != k_len
    {
        crate::bail!("MLU cross-attention F32 mask is not broadcast-compatible")
    }

    let q_storage = mlu_storage(q, "cross-attention q")?;
    let k_storage = mlu_storage(k, "cross-attention k")?;
    let v_storage = mlu_storage(v, "cross-attention v")?;
    let mask_storage = mlu_storage(mask, "cross-attention mask")?;
    let q_desc = q_storage.descriptor(q.layout())?;
    let k_desc = k_storage.descriptor(k.layout())?;
    let v_desc = v_storage.descriptor(v.layout())?;
    let mask_desc = mask_storage.descriptor(mask.layout())?;
    let raw = unsafe {
        m14_masked_cross_attention_f32(
            q_storage.raw_ptr(),
            &q_desc,
            k_storage.raw_ptr(),
            &k_desc,
            v_storage.raw_ptr(),
            &v_desc,
            mask_storage.raw_ptr(),
            &mask_desc,
            softmax_scale as f64,
        )
    };
    let output = MluStorage::from_raw(raw, q_storage.device.clone(), DType::BF16, q.elem_count())?;
    Ok(Tensor::from_storage(
        Storage::Mlu(output),
        (batch, heads, q_len, head_dim),
        BackpropOp::none(),
        false,
    ))
}

/// Builds the exact additive F32 encoder mask on MLU without going through
/// generic dtype/broadcast backend methods.
pub fn additive_attention_mask_f32(mask: &Tensor, q_len: usize, head_count: usize) -> Result<Tensor> {
    let dims = mask.dims();
    if dims.len() != 2 && dims.len() != 3 && dims.len() != 4 {
        crate::bail!("MLU attention mask rank must be 2, 3, or 4")
    }
    if mask.dtype() != DType::BF16 && mask.dtype() != DType::F32 {
        crate::bail!("MLU attention mask must be BF16 or F32")
    }
    if !mask.is_contiguous() {
        crate::bail!("MLU attention mask must be contiguous")
    }
    let batch = dims[0];
    let key_len = *dims.last().unwrap();
    let mask_storage = mlu_storage(mask, "attention mask")?;
    let mask_desc = mask_storage.descriptor(mask.layout())?;
    let raw = unsafe {
        m14_additive_attention_mask_f32(
            mask_storage.raw_ptr(),
            &mask_desc,
            q_len as i64,
            head_count as i64,
        )
    };
    let output_elem_count = batch * head_count * q_len * key_len;
    let output = MluStorage::from_raw(
        raw,
        mask_storage.device.clone(),
        DType::F32,
        output_elem_count,
    )?;
    Ok(Tensor::from_storage(
        Storage::Mlu(output),
        (batch, head_count, q_len, key_len),
        BackpropOp::none(),
        false,
    ))
}

#[derive(Debug, Clone, Copy)]
pub struct MluDevice {
    ordinal: usize,
}

impl MluDevice {
    pub fn new(ordinal: usize) -> Result<Self> {
        check(unsafe { m14_mlu_init() }, "initialization")?;
        let count = unsafe { m14_mlu_device_count() };
        if count <= 0 {
            crate::bail!("MLU backend initialized with no devices")
        }
        if ordinal >= count as usize {
            crate::bail!("MLU ordinal {ordinal} is outside device count {count}")
        }
        Ok(Self { ordinal })
    }
}

#[derive(Debug)]
struct MluTensor {
    raw: NonNull<c_void>,
    _not_send: PhantomData<*mut ()>,
}

// The C++ shim owns an at::Tensor. PyTorch MLU handles are process-wide and
// synchronize through their own stream, so moving the handle between threads is
// safe as long as all tensor access follows the backend contract.
unsafe impl Send for MluTensor {}
unsafe impl Sync for MluTensor {}

impl Drop for MluTensor {
    fn drop(&mut self) {
        unsafe { m14_tensor_free(self.raw.as_ptr()) }
    }
}

fn mlu_storage(tensor: &Tensor, op: &str) -> Result<MluStorage> {
    let storage = tensor.storage();
    match &*storage {
        Storage::Mlu(storage) => Ok(storage.clone()),
        other => crate::bail!("MLU {op} expected an MLU tensor, got {:?}", other.device()),
    }
}

fn require_bf16_contiguous(tensor: &Tensor, name: &str) -> Result<()> {
    if tensor.dtype() != DType::BF16 {
        crate::bail!("MLU {name} must be BF16, got {:?}", tensor.dtype())
    }
    if !tensor.is_contiguous() {
        crate::bail!("MLU {name} must be contiguous")
    }
    Ok(())
}

fn storage_from_host(
    device: &MluDevice,
    dtype: DType,
    host: *const c_void,
    elem_count: usize,
) -> Result<MluStorage> {
    let code = dtype_code(dtype)?;
    let raw = unsafe { m14_tensor_from_cpu(code, host, elem_count as u64) };
    MluStorage::from_raw(raw, device.clone(), dtype, elem_count)
}

fn storage_from_cpu(device: &MluDevice, storage: &CpuStorage) -> Result<MluStorage> {
    match storage {
        CpuStorage::BF16(values) => storage_from_host(
            device,
            DType::BF16,
            values.as_ptr().cast(),
            values.len(),
        ),
        CpuStorage::F32(values) => storage_from_host(
            device,
            DType::F32,
            values.as_ptr().cast(),
            values.len(),
        ),
        CpuStorage::U32(values) => storage_from_host(
            device,
            DType::U32,
            values.as_ptr().cast(),
            values.len(),
        ),
        CpuStorage::U8(values) => storage_from_host(
            device,
            DType::U8,
            values.as_ptr().cast(),
            values.len(),
        ),
        other => crate::bail!(
            "MLU storage does not support CPU upload dtype {:?}",
            other.dtype()
        ),
    }
}

#[derive(Clone, Debug)]
pub struct MluStorage {
    tensor: Arc<MluTensor>,
    device: MluDevice,
    dtype: DType,
    storage_elems: usize,
}

impl MluStorage {
    fn raw_ptr(&self) -> *const c_void {
        self.tensor.raw.as_ptr().cast_const()
    }

    fn from_raw(
        raw: *mut c_void,
        device: MluDevice,
        dtype: DType,
        storage_elems: usize,
    ) -> Result<Self> {
        let raw = NonNull::new(raw).ok_or_else(|| crate::Error::Msg(last_error()).bt())?;
        Ok(Self {
            tensor: Arc::new(MluTensor {
                raw,
                _not_send: PhantomData,
            }),
            device,
            dtype,
            storage_elems,
        })
    }

    fn descriptor(&self, layout: &Layout) -> Result<M14ViewDesc> {
        let dims = layout.dims();
        if dims.len() > M14_MAX_RANK {
            crate::bail!("MLU descriptor rank {} exceeds {M14_MAX_RANK}", dims.len())
        }
        let mut result = M14ViewDesc {
            dtype: dtype_code(self.dtype)?,
            rank: dims.len() as i32,
            elem_count: layout.shape().elem_count() as u64,
            offset: layout.start_offset() as u64,
            storage_elems: self.storage_elems as u64,
            dims: [0; M14_MAX_RANK],
            strides: [0; M14_MAX_RANK],
        };
        for (index, (&dim, &stride)) in dims.iter().zip(layout.stride()).enumerate() {
            result.dims[index] = dim as u64;
            result.strides[index] = stride as u64;
        }
        check(
            unsafe { m14_descriptor_validate(&result, result.dtype, 0) },
            "descriptor validation",
        )?;
        Ok(result)
    }
}

impl BackendStorage for MluStorage {
    type Device = MluDevice;

    fn try_clone(&self, layout: &Layout) -> Result<Self> {
        let desc = self.descriptor(layout)?;
        let raw = unsafe { m14_tensor_clone_view(self.raw_ptr(), &desc) };
        Self::from_raw(
            raw,
            self.device.clone(),
            self.dtype,
            layout.shape().elem_count(),
        )
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        let desc = M14ViewDesc {
            dtype: dtype_code(self.dtype)?,
            rank: 1,
            elem_count: self.storage_elems as u64,
            offset: 0,
            storage_elems: self.storage_elems as u64,
            dims: [self.storage_elems as u64, 0, 0, 0, 0, 0, 0, 0],
            strides: [1, 0, 0, 0, 0, 0, 0, 0],
        };
        macro_rules! readback {
            ($variant:ident, $ty:ty) => {{
                let mut values = vec![<$ty>::default(); self.storage_elems];
                check(
                    unsafe {
                        m14_tensor_to_cpu(
                            self.raw_ptr(),
                            &desc,
                            values.as_mut_ptr().cast(),
                            std::mem::size_of_val(values.as_slice()) as u64,
                        )
                    },
                    "CPU readback",
                )?;
                Ok(CpuStorage::$variant(values))
            }};
        }
        match self.dtype {
            DType::BF16 => readback!(BF16, bf16),
            DType::F32 => readback!(F32, f32),
            DType::U32 => readback!(U32, u32),
            DType::U8 => readback!(U8, u8),
            other => crate::bail!("MLU storage does not support readback dtype {other:?}"),
        }
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_affine(self.raw_ptr(), &desc, mul, add)
        };
        Self::from_raw(
            raw,
            self.device.clone(),
            self.dtype,
            layout.shape().elem_count(),
        )
    }

    fn powf(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(unsupported("powf"))
    }

    fn elu(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(unsupported("elu"))
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, sum_dims: &[usize]) -> Result<Self> {
        let desc = self.descriptor(layout)?;
        let axes: Vec<i64> = sum_dims.iter().map(|&dim| dim as i64).collect();
        let raw = unsafe {
            m14_tensor_reduce(
                reduce_opcode(op),
                self.raw_ptr(),
                &desc,
                axes.as_ptr(),
                axes.len() as i32,
            )
        };
        let output_dtype = match op {
            ReduceOp::ArgMin | ReduceOp::ArgMax => DType::U32,
            _ => self.dtype,
        };
        let output_elems = layout
            .dims()
            .iter()
            .enumerate()
            .filter(|(index, _)| !sum_dims.contains(index))
            .map(|(_, &dim)| dim)
            .product::<usize>();
        Self::from_raw(raw, self.device.clone(), output_dtype, output_elems)
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_layout: &Layout, rhs_layout: &Layout) -> Result<Self> {
        let left_desc = self.descriptor(lhs_layout)?;
        let right_desc = rhs.descriptor(rhs_layout)?;
        let raw = unsafe {
            m14_tensor_compare(
                compare_opcode(op),
                self.raw_ptr(),
                &left_desc,
                rhs.raw_ptr(),
                &right_desc,
            )
        };
        Self::from_raw(
            raw,
            self.device.clone(),
            DType::U8,
            lhs_layout.shape().elem_count(),
        )
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        let desc = self.descriptor(layout)?;
        let target = dtype_code(dtype)?;
        let raw = unsafe { m14_tensor_to_dtype(self.raw_ptr(), &desc, target) };
        Self::from_raw(
            raw,
            self.device.clone(),
            dtype,
            layout.shape().elem_count(),
        )
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_unary(unary_opcode(B::KERNEL)?, self.raw_ptr(), &desc)
        };
        Self::from_raw(
            raw,
            self.device.clone(),
            self.dtype,
            layout.shape().elem_count(),
        )
    }

    fn binary_impl<B: BinaryOpT>(&self, rhs: &Self, lhs_layout: &Layout, rhs_layout: &Layout) -> Result<Self> {
        let left_desc = self.descriptor(lhs_layout)?;
        let right_desc = rhs.descriptor(rhs_layout)?;
        let raw = unsafe {
            m14_tensor_binary(
                binary_opcode(B::KERNEL)?,
                self.raw_ptr(),
                &left_desc,
                rhs.raw_ptr(),
                &right_desc,
            )
        };
        Self::from_raw(
            raw,
            self.device.clone(),
            self.dtype,
            lhs_layout.shape().elem_count(),
        )
    }

    fn where_cond(&self, cond: &Layout, on_true: &Self, true_layout: &Layout, on_false: &Self, false_layout: &Layout) -> Result<Self> {
        let condition_desc = self.descriptor(cond)?;
        let true_desc = on_true.descriptor(true_layout)?;
        let false_desc = on_false.descriptor(false_layout)?;
        let raw = unsafe {
            m14_tensor_where(
                self.raw_ptr(),
                &condition_desc,
                on_true.raw_ptr(),
                &true_desc,
                on_false.raw_ptr(),
                &false_desc,
            )
        };
        Self::from_raw(
            raw,
            self.device.clone(),
            on_true.dtype,
            true_layout.shape().elem_count(),
        )
    }

    fn conv1d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        Err(unsupported("conv1d"))
    }

    fn conv_transpose1d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        Err(unsupported("conv_transpose1d"))
    }

    fn conv2d(
        &self,
        input_layout: &Layout,
        kernel: &Self,
        kernel_layout: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        if self.dtype != kernel.dtype {
            crate::bail!("MLU conv2d input and kernel dtype mismatch")
        }
        if input_layout.dims().len() != 4 || kernel_layout.dims().len() != 4 {
            crate::bail!("MLU conv2d requires rank-4 input and kernel layouts")
        }
        let input_desc = self.descriptor(input_layout)?;
        let kernel_desc = kernel.descriptor(kernel_layout)?;
        let raw = unsafe {
            m14_tensor_conv2d(
                self.raw_ptr(),
                &input_desc,
                kernel.raw_ptr(),
                &kernel_desc,
                params.stride as i64,
                params.stride as i64,
                params.padding as i64,
                params.padding as i64,
                params.dilation as i64,
                params.dilation as i64,
                1,
            )
        };
        let output_elems = params.out_dims().into_iter().product();
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn conv_transpose2d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        Err(unsupported("conv_transpose2d"))
    }

    fn avg_pool2d(&self, layout: &Layout, k: (usize, usize), stride: (usize, usize)) -> Result<Self> {
        let (_batch, _channels, height, width) = layout.shape().dims4()?;
        if k.0 == 0 || k.1 == 0 || stride.0 == 0 || stride.1 == 0 {
            crate::bail!("MLU avg_pool2d parameters must be positive")
        }
        if height < k.0 || width < k.1 {
            crate::bail!("MLU avg_pool2d kernel exceeds input shape")
        }
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_avg_pool2d(
                self.raw_ptr(),
                &desc,
                k.0 as i64,
                k.1 as i64,
                stride.0 as i64,
                stride.1 as i64,
            )
        };
        let output_elems = layout.shape().elem_count()
            / height
            / width
            * ((height - k.0) / stride.0 + 1)
            * ((width - k.1) / stride.1 + 1);
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn max_pool2d(&self, layout: &Layout, k: (usize, usize), stride: (usize, usize)) -> Result<Self> {
        let (_batch, _channels, height, width) = layout.shape().dims4()?;
        if k.0 == 0 || k.1 == 0 || stride.0 == 0 || stride.1 == 0 {
            crate::bail!("MLU max_pool2d parameters must be positive")
        }
        if height < k.0 || width < k.1 {
            crate::bail!("MLU max_pool2d kernel exceeds input shape")
        }
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_max_pool2d(
                self.raw_ptr(),
                &desc,
                k.0 as i64,
                k.1 as i64,
                stride.0 as i64,
                stride.1 as i64,
            )
        };
        let output_elems = layout.shape().elem_count()
            / height
            / width
            * ((height - k.0) / stride.0 + 1)
            * ((width - k.1) / stride.1 + 1);
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn upsample_nearest1d(&self, layout: &Layout, out_size: usize) -> Result<Self> {
        if out_size == 0 {
            crate::bail!("MLU upsample_nearest1d output size must be positive")
        }
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_upsample_nearest1d(
                self.raw_ptr(),
                &desc,
                out_size as i64,
            )
        };
        let output_elems = layout.shape().elem_count() / layout.dims()[2] * out_size;
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn upsample_nearest2d(&self, layout: &Layout, out_h: usize, out_w: usize) -> Result<Self> {
        if out_h == 0 || out_w == 0 {
            crate::bail!("MLU upsample_nearest2d output shape must be positive")
        }
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_upsample_nearest2d(
                self.raw_ptr(),
                &desc,
                out_h as i64,
                out_w as i64,
            )
        };
        let output_elems = layout.shape().elem_count()
            / layout.dims()[2]
            / layout.dims()[3]
            * out_h
            * out_w;
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn upsample_bilinear2d(
        &self,
        layout: &Layout,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        if out_h == 0 || out_w == 0 {
            crate::bail!("MLU upsample_bilinear2d output shape must be positive")
        }
        let desc = self.descriptor(layout)?;
        let raw = unsafe {
            m14_tensor_upsample_bilinear2d(
                self.raw_ptr(),
                &desc,
                out_h as i64,
                out_w as i64,
                if align_corners { 1 } else { 0 },
                if scale_h.is_some() { 1 } else { 0 },
                scale_h.unwrap_or(0.0),
                if scale_w.is_some() { 1 } else { 0 },
                scale_w.unwrap_or(0.0),
            )
        };
        let output_elems = layout.shape().elem_count()
            / layout.dims()[2]
            / layout.dims()[3]
            * out_h
            * out_w;
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn gather(&self, layout: &Layout, ids: &Self, ids_layout: &Layout, dim: usize) -> Result<Self> {
        if ids.dtype != DType::U32 {
            crate::bail!("MLU gather requires U32 indexes")
        }
        let input_desc = self.descriptor(layout)?;
        let indexes_desc = ids.descriptor(ids_layout)?;
        let raw = unsafe {
            m14_tensor_gather(
                self.raw_ptr(),
                &input_desc,
                ids.raw_ptr(),
                &indexes_desc,
                dim as i64,
            )
        };
        Self::from_raw(
            raw,
            self.device.clone(),
            self.dtype,
            ids_layout.shape().elem_count(),
        )
    }

    fn scatter_set(&mut self, _: &Layout, _: &Self, _: &Layout, _: &Self, _: &Layout, _: usize) -> Result<()> {
        Err(unsupported("scatter_set"))
    }

    fn scatter_add_set(&mut self, _: &Layout, _: &Self, _: &Layout, _: &Self, _: &Layout, _: usize) -> Result<()> {
        Err(unsupported("scatter_add_set"))
    }

    fn index_select(&self, ids: &Self, layout: &Layout, ids_layout: &Layout, dim: usize) -> Result<Self> {
        if ids.dtype != DType::U32 {
            crate::bail!("MLU index_select requires U32 indexes")
        }
        let input_desc = self.descriptor(layout)?;
        let indexes_desc = ids.descriptor(ids_layout)?;
        let raw = unsafe {
            m14_tensor_index_select(
                self.raw_ptr(),
                &input_desc,
                ids.raw_ptr(),
                &indexes_desc,
                dim as i64,
            )
        };
        let indexes_len = ids_layout.shape().elem_count();
        let output_elems = layout
            .dims()
            .iter()
            .enumerate()
            .map(|(index, &size)| if index == dim { indexes_len } else { size })
            .product::<usize>();
        Self::from_raw(raw, self.device.clone(), self.dtype, output_elems)
    }

    fn index_add(&self, _: &Layout, _: &Self, _: &Layout, _: &Self, _: &Layout, _: usize) -> Result<Self> {
        Err(unsupported("index_add"))
    }

    fn matmul(
        &self,
        rhs: &Self,
        dims: (usize, usize, usize, usize),
        left_layout: &Layout,
        right_layout: &Layout,
    ) -> Result<Self> {
        let (batching, rows, columns, reduction) = dims;
        let context = || format!(
            "Candle bmnk={dims:?}, lhs {:?} {:?} strides {:?} offset {}, rhs {:?} {:?} strides {:?} offset {}",
            self.dtype, left_layout.dims(), left_layout.stride(), left_layout.start_offset(),
            rhs.dtype, right_layout.dims(), right_layout.stride(), right_layout.start_offset(),
        );
        if self.dtype != DType::BF16 || rhs.dtype != DType::BF16 {
            crate::bail!("MLU typed GEMM requires BF16 inputs ({})", context());
        }
        let descriptor_matches = |layout: &Layout, matrix: [usize; 2]| {
            layout.dims().split_last_chunk::<2>().is_some_and(|(prefix, tail)| {
                *tail == matrix && prefix.iter().try_fold(1usize, |size, &axis| {
                    size.checked_mul(axis)
                }) == Some(batching)
            })
        };
        if left_layout.dims().len() != right_layout.dims().len()
            || !descriptor_matches(left_layout, [rows, reduction])
            || !descriptor_matches(right_layout, [reduction, columns])
        {
            crate::bail!("MLU typed GEMM layout dimensions disagree ({})", context());
        }
        let output_elems = batching.checked_mul(rows).and_then(|size| size.checked_mul(columns))
            .ok_or_else(|| crate::Error::Msg(format!("MLU GEMM output size overflow ({})", context())))?;
        let left_desc = self.descriptor(left_layout)?;
        let right_desc = rhs.descriptor(right_layout)?;
        let raw = unsafe {
            m14_candle_matmul_bf16_f32_accum(
                self.raw_ptr(),
                &left_desc,
                rhs.raw_ptr(),
                &right_desc,
                batching as i64,
                rows as i64,
                columns as i64,
                reduction as i64,
            )
        };
        Self::from_raw(raw, self.device.clone(), DType::BF16, output_elems)
            .map_err(|error| crate::Error::Msg(format!("MLU BF16 GEMM failed ({}): {error}", context())))
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_layout: &Layout) -> Result<()> {
        if self.dtype != dst.dtype {
            crate::bail!("MLU copy dtype mismatch")
        }
        let desc = self.descriptor(src_layout)?;
        check(
            unsafe {
                m14_tensor_copy_strided(
                    self.raw_ptr(),
                    &desc,
                    dst.tensor.raw.as_ptr(),
                    dst_offset as u64,
                )
            },
            "strided copy",
        )
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        if self.dtype != dst.dtype || !self.device.same_device(&dst.device) {
            crate::bail!("MLU copy2d requires equal dtype and device")
        }
        if d1 == 0 || d2 == 0 {
            return Ok(());
        }
        let shape = Shape::from((d1, d2));
        let source = self.descriptor(&Layout::new(shape.clone(), vec![src_stride1, 1], src_offset))?;
        let target = dst.descriptor(&Layout::new(shape, vec![dst_stride1, 1], dst_offset))?;
        check(
            unsafe {
                m14_tensor_copy_views(self.raw_ptr(), &source, dst.tensor.raw.as_ptr(), &target)
            },
            "copy2d",
        )
    }

    fn const_set(&mut self, value: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        let desc = self.descriptor(layout)?;
        check(
            unsafe {
                m14_tensor_fill(self.tensor.raw.as_ptr(), &desc, value.to_f64())
            },
            "const set",
        )
    }
}

impl BackendDevice for MluDevice {
    type Storage = MluStorage;

    fn new(ordinal: usize) -> Result<Self> {
        Self::new(ordinal)
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Mlu {
            gpu_id: self.ordinal,
        }
    }

    fn same_device(&self, other: &Self) -> bool {
        self.ordinal == other.ordinal
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let storage = unsafe { self.alloc_uninit(shape, dtype)? };
        let layout = Layout::contiguous(shape.clone());
        let mut storage = storage;
        storage.const_set(crate::scalar::Scalar::zero(dtype), &layout)?;
        Ok(storage)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let code = dtype_code(dtype)?;
        let elem_count = shape.elem_count();
        let raw = m14_tensor_alloc(code, elem_count as u64);
        Self::Storage::from_raw(raw, self.clone(), dtype, elem_count)
    }

    fn storage_from_slice<T: crate::WithDType>(&self, data: &[T]) -> Result<Self::Storage> {
        storage_from_host(self, T::DTYPE, data.as_ptr().cast(), data.len())
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        storage_from_cpu(self, storage)
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        storage_from_cpu(self, &storage)
    }

    fn rand_uniform(&self, _: &Shape, _: DType, _: f64, _: f64) -> Result<Self::Storage> {
        Err(unsupported("rand_uniform"))
    }

    fn rand_normal(&self, _: &Shape, _: DType, _: f64, _: f64) -> Result<Self::Storage> {
        Err(unsupported("rand_normal"))
    }

    fn set_seed(&self, _: u64) -> Result<()> {
        Err(unsupported("set_seed"))
    }

    fn get_current_seed(&self) -> Result<u64> {
        Err(unsupported("get_current_seed"))
    }

    fn synchronize(&self) -> Result<()> {
        check(unsafe { m14_mlu_synchronize() }, "synchronize")
    }
}
