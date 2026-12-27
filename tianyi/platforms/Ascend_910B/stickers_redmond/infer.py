from tianyi.models.diffusion_lora import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_stickers(config, device):
    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return pipe


if __name__ == "__main__":
    with fp32_attention():
        main("stickers_redmond", load_stickers)
