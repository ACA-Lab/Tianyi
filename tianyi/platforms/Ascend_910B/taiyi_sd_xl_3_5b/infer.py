from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_taiyi(config, device):
    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return pipe


if __name__ == "__main__":
    with fp32_attention():
        main("taiyi_sd_xl_3_5b", load_taiyi)
