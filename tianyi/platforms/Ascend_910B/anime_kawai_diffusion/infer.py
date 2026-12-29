from tianyi.models.anime_kawai_diffusion.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import use_quick_gelu
from tianyi.platforms.Ascend_910B.stable_diffusion import cpu_multistep, main


def load(config, device):
    pipe = load_pipeline(config, device=device)
    use_quick_gelu(pipe.text_encoder)
    return cpu_multistep(pipe)


def unmasked(query, key, mask):
    return (
        mask is None
        and query.ndim == key.ndim == 4
        and query.shape[:2] == key.shape[:2]
    )


if __name__ == "__main__":
    with fp32_attention(query_chunk=512, chunk_threshold=0, select=unmasked):
        main("anime_kawai_diffusion", load)
