"""Run the native Krea 2 HD graph with MLU-compatible FP8 decoding."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import force_full_load, run


def prepare():
    import comfy_kitchen
    from comfy import model_sampling
    from comfy.k_diffusion import sampling

    torch.set_num_threads(8)
    native_dequantize = comfy_kitchen.dequantize_per_tensor_fp8
    native_log_snr = sampling.sigma_to_half_log_snr
    fp8_tables = {}

    def dequantize(weight, scale, output_type=torch.bfloat16):
        if weight.device.type != "mlu" or weight.dtype != torch.float8_e4m3fn:
            return native_dequantize(weight, scale, output_type)
        key = (weight.device, output_type)
        if key not in fp8_tables:
            # Decode every raw byte with the original CPU cast.
            codes = torch.arange(256, dtype=torch.uint8, device="cpu")
            fp8_tables[key] = (
                codes.view(torch.float8_e4m3fn).to(output_type).to(weight.device)
            )
        indices = weight.contiguous().view(torch.uint8).flatten().to(torch.int32)
        decoded = fp8_tables[key].index_select(0, indices).reshape(weight.shape)
        return decoded * scale.to(dtype=output_type)

    def sigma_to_half_log_snr(sigma, model):
        if sigma.device.type == "mlu" and isinstance(model, model_sampling.CONST):
            return native_log_snr(sigma.cpu(), model).to(sigma.device)
        return native_log_snr(sigma, model)

    comfy_kitchen.dequantize_per_tensor_fp8 = dequantize
    sampling.sigma_to_half_log_snr = sigma_to_half_log_snr
    force_full_load()


if __name__ == "__main__":
    run(prepare)
