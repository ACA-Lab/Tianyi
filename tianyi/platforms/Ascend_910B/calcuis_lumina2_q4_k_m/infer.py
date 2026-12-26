import torch

from tianyi.platforms.Ascend_910B.lumina import main


def load_gguf(graph):
    import comfy.sd
    import folder_paths
    import nodes
    from calcuis_nodes.pig import dequantize_tensor, is_quantized, load_gguf_sd

    path = folder_paths.get_full_path_or_raise(
        "unet", graph["24"]["inputs"]["gguf_name"]
    )
    state, extra = load_gguf_sd(path)
    # The NPU right-shift kernel cannot broadcast the Q4_K bit offsets.
    for key, tensor in state.items():
        if is_quantized(tensor):
            tensor = dequantize_tensor(tensor, dtype=torch.bfloat16)
        state[key] = tensor.as_subclass(torch.Tensor)
    model = comfy.sd.load_diffusion_model_state_dict(
        state, model_options={"dtype": torch.bfloat16}, metadata=extra["metadata"]
    )
    del state
    clip = nodes.CLIPLoader().load_clip(**graph["27"]["inputs"])[0]
    vae = nodes.VAELoader().load_vae(**graph["19"]["inputs"])[0]
    return model, clip, vae


if __name__ == "__main__":
    main("calcuis_lumina2_q4_k_m", load_gguf)
