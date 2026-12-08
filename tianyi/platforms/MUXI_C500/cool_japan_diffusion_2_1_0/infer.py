"""Run Cool Japan Diffusion 2.1.0 on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.cool_japan_diffusion_2_1_0 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._clip_attention import use_causal_sdpa
from tianyi.platforms.MUXI_C500._philox import prepare_pndm_latents


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_causal_sdpa(pipe.text_encoder)
    pipe.prepare_latents = partial(prepare_pndm_latents, pipe.prepare_latents)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
