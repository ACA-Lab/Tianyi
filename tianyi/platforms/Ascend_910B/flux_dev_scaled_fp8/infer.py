"""Load FLUX.1 Dev using the checkpoint's per-layer FP8 scales."""

import json

import torch

from tianyi.platforms.Ascend_910B.comfy_flux import main


def load_model(graph):
    import comfy.sd
    import comfy.utils
    import comfy_kitchen
    import folder_paths
    import nodes

    name = graph["1"]["inputs"]["unet_name"]
    path = folder_paths.get_full_path_or_raise("diffusion_models", name)
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    layers = json.loads(metadata.pop("_quantization_metadata"))["layers"]
    for layer, spec in layers.items():
        if spec["format"] != "float8_e4m3fn":
            raise ValueError(f"Unsupported quantization for {layer}: {spec}")
        weight = layer + ".weight"
        scale = state.pop(layer + ".weight_scale")
        del state[layer + ".input_scale"]
        state[weight] = comfy_kitchen.dequantize_per_tensor_fp8(
            state[weight], scale, torch.bfloat16
        )
    model = comfy.sd.load_diffusion_model_state_dict(
        state, model_options={"dtype": torch.bfloat16}, metadata=metadata
    )
    clip = nodes.DualCLIPLoader().load_clip(**graph["2"]["inputs"])[0]
    vae = nodes.VAELoader().load_vae(**graph["3"]["inputs"])[0]
    return model, clip, vae, nodes.VAEDecode()


if __name__ == "__main__":
    main("flux_dev_scaled_fp8", load_model)
