from tianyi.models.playground_v2_1024px_aesthetic.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.euler_scalars import use_euler_scalars
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_playground(config, device):
    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return use_euler_scalars(pipe)


def unet_attention(query, key, mask):
    tokens = query.size(-2)
    return mask is None and tokens in (256, 1024) and key.size(-2) in (tokens, 77)


if __name__ == "__main__":
    with fp32_attention(select=unet_attention):
        main("playground_v2_1024px_aesthetic", load_playground)
