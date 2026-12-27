from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_rising(config, device):
    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return pipe


if __name__ == "__main__":
    with fp32_attention():
        main("e621_rising_v3", load_rising)
