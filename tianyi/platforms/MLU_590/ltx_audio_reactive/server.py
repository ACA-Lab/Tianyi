"""Run stock ComfyUI with the LTX Audio Reactive MLU numeric ports."""

import runpy
import sys
from functools import wraps

import torch


def install_weight_decode(kitchen):
    nvfp4 = kitchen.dequantize_nvfp4
    fp8 = kitchen.dequantize_per_tensor_fp8

    @wraps(nvfp4)
    def decode_nvfp4(
        qx, per_tensor_scale, block_scales, output_type=None, hi_first=True
    ):
        output_type = output_type or torch.bfloat16
        if qx.device.type != "mlu":
            return nvfp4(qx, per_tensor_scale, block_scales, output_type, hi_first)
        decoded = nvfp4(
            qx.cpu(), per_tensor_scale.cpu(), block_scales.cpu(), output_type, hi_first
        )
        return decoded.to(qx.device)

    @wraps(fp8)
    def decode_fp8(x, scale, output_type=None):
        output_type = output_type or torch.bfloat16
        if x.device.type != "mlu":
            return fp8(x, scale, output_type)
        return fp8(x.cpu(), scale.cpu(), output_type).to(x.device)

    kitchen.dequantize_nvfp4 = decode_nvfp4
    kitchen.dequantize_per_tensor_fp8 = decode_fp8


def install_rope(llama):
    source = llama.precompute_freqs_cis

    def move(frequencies, device):
        if torch.is_tensor(frequencies):
            return frequencies.to(device)
        return type(frequencies)(move(value, device) for value in frequencies)

    @wraps(source)
    def rope(
        head_dim,
        position_ids,
        theta,
        rope_scale=None,
        rope_dims=None,
        device=None,
        interleaved_mrope=False,
    ):
        if device is None or torch.device(device).type != "mlu":
            return source(
                head_dim,
                position_ids,
                theta,
                rope_scale,
                rope_dims,
                device,
                interleaved_mrope,
            )
        frequencies = source(
            head_dim,
            position_ids.cpu(),
            theta,
            rope_scale,
            rope_dims,
            torch.device("cpu"),
            interleaved_mrope,
        )
        return move(frequencies, device)

    llama.precompute_freqs_cis = rope


def register_loader(nodes):
    import comfy.lora
    import comfy.lora_convert
    import comfy.sd
    import comfy.utils
    import folder_paths

    class LTXAudioReactiveLoRA(nodes.LoraLoaderModelOnly):
        def load_lora_model_only(self, model, lora_name, strength_model):
            path = folder_paths.get_full_path_or_raise("loras", lora_name)
            weights = comfy.utils.load_torch_file(path, safe_load=True)
            expected = sum(
                key.endswith((".lora_A.weight", ".lora_down.weight")) for key in weights
            )
            keys = comfy.lora.model_lora_keys_unet(model.model, {})
            mapped = comfy.lora.load_lora(
                comfy.lora_convert.convert_lora(weights), keys
            )
            if not expected or len(mapped) != expected:
                raise ValueError(f"Mapped {len(mapped)} of {expected} LTX LoRA targets")
            patched, _ = comfy.sd.load_lora_for_models(
                model, None, weights, strength_model, 0
            )
            return (patched,)

    nodes.NODE_CLASS_MAPPINGS["LTXAudioReactiveLoRA"] = LTXAudioReactiveLoRA


def main():
    sys.modules["triton"] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.mlu.set_device(0)
    torch.set_num_threads(8)
    set_precision(convolution_tf32=False)

    import comfy.options

    comfy.options.enable_args_parsing()

    import comfy.model_management as memory
    import comfy_kitchen

    original_bf16 = memory.should_use_bf16

    @wraps(original_bf16)
    def use_bf16(device=None, *args, **kwargs):
        resolved = memory.get_torch_device() if device is None else device
        return resolved.type == "mlu" or original_bf16(device, *args, **kwargs)

    memory.should_use_bf16 = use_bf16
    install_weight_decode(comfy_kitchen)

    import comfy.text_encoders.llama as llama
    import nodes

    install_rope(llama)
    register_loader(nodes)
    runpy.run_path("main.py", run_name="__main__")


if __name__ == "__main__":
    main()
