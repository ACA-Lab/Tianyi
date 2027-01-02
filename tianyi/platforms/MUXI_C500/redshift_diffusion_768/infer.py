"""Run Redshift Diffusion 768 on MetaX C500."""

from functools import wraps
from pathlib import Path

from torch import Tensor
from transformers.utils import ModelOutput

from tianyi.models.redshift_diffusion_768 import infer
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline


def first_row(output):
    if isinstance(output, Tensor):
        return output[:1]
    if isinstance(output, tuple):
        return tuple(first_row(item) for item in output)
    return output


def use_clip_batch_two(encoder):
    original = encoder.forward

    @wraps(original)
    def forward(input_ids, attention_mask=None, **options):
        if input_ids.shape[0] != 1:
            return original(input_ids, attention_mask=attention_mask, **options)
        # Duplicate the row for the C500 CLIP kernel and keep the first result.
        if attention_mask is not None:
            attention_mask = attention_mask.repeat(2, 1)
        output = original(
            input_ids.repeat(2, 1), attention_mask=attention_mask, **options
        )
        if isinstance(output, ModelOutput):
            return type(output)(
                **{name: first_row(value) for name, value in output.items()}
            )
        return first_row(output)

    encoder.forward = forward


def load_pipeline(config):
    pipe = load_tiled_pipeline(config, outputs=(".to_out.0", ".proj_out"))
    use_clip_batch_two(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
