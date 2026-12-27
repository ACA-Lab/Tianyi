from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import main


def load_flash(config, device):
    pipe = load_pipeline(config, device=device)
    # Only the U-Net needs FP32 attention. Each query block sees every key.
    attention = fp32_attention(query_chunk=512, chunk_threshold=512)
    pipe.unet.forward = attention(pipe.unet.forward)
    return pipe


if __name__ == "__main__":
    main("sdxl_flash", load_flash)
