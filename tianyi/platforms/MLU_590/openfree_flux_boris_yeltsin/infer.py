"""Generate portraits with the FLUX Boris Yeltsin LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run


def prepare_pipeline(pipe):
    # FluxPosEmbed computes the rotary frequencies in float64.
    embedding = pipe.transformer.pos_embed
    forward = embedding.forward

    def position_embedding(ids):
        cosine, sine = forward(ids.cpu())
        return cosine.to(ids.device), sine.to(ids.device)

    embedding.forward = position_embedding


if __name__ == "__main__":
    run("openfree_flux_boris_yeltsin", __doc__, prepare_pipeline=prepare_pipeline)
