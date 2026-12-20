"""Generate images with Nucleus-Image on MetaX C500."""

import os
from functools import wraps
from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, **sampling):
    # CPU offload reinstalls the forward hooks after each image.
    transformer = pipe.transformer
    forward = transformer.forward

    @wraps(forward)
    def cached_forward(*args, **kwargs):
        encoder = kwargs["encoder_hidden_states"]
        key = (id(encoder), encoder.data_ptr(), tuple(encoder.shape))
        with transformer.cache_context(str(key)):
            return forward(*args, **kwargs)

    transformer.forward = cached_forward
    try:
        return generate_image(pipe, prompt, **sampling)
    finally:
        if transformer.forward is cached_forward:
            transformer.forward = forward
        transformer._reset_stateful_cache()


if __name__ == "__main__":
    os.environ["DIFFUSERS_ATTN_BACKEND"] = "native"
    from tianyi.models.nucleus_image import infer

    config = Path(infer.__file__).with_name("config.json")
    run_cli(infer.load_pipeline, config, __doc__, generate=generate)
