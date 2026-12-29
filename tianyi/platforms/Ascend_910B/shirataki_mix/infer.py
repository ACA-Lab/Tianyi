from tianyi.models.shirataki_mix.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def unmasked(query, key, mask):
    return (
        mask is None
        and query.ndim == key.ndim == 4
        and query.shape[:2] == key.shape[:2]
    )


if __name__ == "__main__":
    with fp32_attention(query_chunk=512, chunk_threshold=0, select=unmasked):
        main("shirataki_mix", load_pipeline)
