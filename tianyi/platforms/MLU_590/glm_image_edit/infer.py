"""Edit one photograph with GLM-Image on MLU590."""

import sys
from functools import wraps
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


class ShortPrior(RuntimeError):
    """The vision model returned EOS before filling the target grid."""


def check_prior_length(encoder):
    generate = encoder.generate

    @wraps(generate)
    def checked(**kwargs):
        output = generate(**kwargs)
        tokens = output[0, kwargs["input_ids"].shape[1] :]
        required = kwargs["max_new_tokens"] - 1
        if (
            0 < len(tokens) < required
            and tokens[-1].item() == encoder.generation_config.eos_token_id
        ):
            raise ShortPrior(f"Expected {required} image tokens, got {len(tokens)}")
        return output

    encoder.generate = checked


def edit(pipe, request, sampling):
    from tianyi.models.glm_image_edit.infer import edit as generate

    encoder = pipe.vision_language_encoder
    try:
        generate(pipe, request, sampling, device="mlu:0")
    except ShortPrior:
        previous = encoder.config.text_config._attn_implementation
        encoder.set_attn_implementation("eager")
        try:
            generate(pipe, request, sampling, device="mlu:0")
        finally:
            encoder.set_attn_implementation(previous)


def load_pipeline(config):
    from tianyi.models.glm_image_edit import infer

    pipe = infer.load_pipeline(config, device="mlu")
    check_prior_length(pipe.vision_language_encoder)
    return pipe


def main():
    for name in ("apex", "deepspeed", "transformer_engine", "peft", "xformers"):
        sys.modules[name] = None

    import transformers.utils

    transformers.utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/glm_image_edit/config.json"
    run_cli(load_pipeline, edit, config, __doc__)


if __name__ == "__main__":
    main()
