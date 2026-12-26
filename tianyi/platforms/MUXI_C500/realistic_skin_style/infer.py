"""Generate images with Realistic Skin Style on MetaX C500."""

from pathlib import Path

import torch
from transformers.utils import ModelOutput

from tianyi.models.realistic_skin_style import infer


def first_row(value):
    if isinstance(value, tuple):
        return tuple(first_row(item) for item in value)
    return value[:1] if isinstance(value, torch.Tensor) else value


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    encode = pipe.text_encoder.forward

    def forward(input_ids, attention_mask=None, position_ids=None, **kwargs):
        if input_ids.shape[0] != 1:
            return encode(input_ids, attention_mask, position_ids, **kwargs)

        # The C500 CLIP kernel needs two rows for this checkpoint at batch size one.
        def duplicate(value):
            if value is not None and value.shape[0] == 1:
                return torch.cat((value, value))
            return value

        result = encode(
            duplicate(input_ids),
            duplicate(attention_mask),
            duplicate(position_ids),
            **kwargs,
        )
        if isinstance(result, ModelOutput):
            return type(result)(
                **{key: first_row(value) for key, value in result.items()}
            )
        return first_row(result)

    pipe.text_encoder.forward = forward
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
