import torch

from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import decode_weights, main


def city96_nodes():
    import comfy.model_management as mm
    from comfy.supported_models import QwenImage
    from gguf_nodes import NODE_CLASS_MAPPINGS, loader, nodes

    install()
    if (
        mm.unet_dtype(supported_dtypes=QwenImage.supported_inference_dtypes)
        != torch.bfloat16
    ):
        raise RuntimeError("Qwen-Image GGUF requires a BF16 denoiser")
    nodes.gguf_sd_loader = decode_weights(
        nodes.gguf_sd_loader, loader, "qwen-image-Q4_K_M.gguf"
    )
    return NODE_CLASS_MAPPINGS


if __name__ == "__main__":
    main(
        "city96_qwen_image_q4_k_m",
        (),
        "102",
        prompt_node="100",
        seed_node="95",
        plugin=city96_nodes,
    )
