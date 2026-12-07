"""Run Future Diffusion on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.future_diffusion import infer


def encode_prompt(encode, input_ids, attention_mask=None):
    if input_ids.shape[0] != 1:
        return encode(input_ids, attention_mask=attention_mask)
    # Two identical rows keep the C500 CLIP kernel on its working path.
    if attention_mask is not None:
        attention_mask = attention_mask.repeat(2, 1)
    output = encode(input_ids.repeat(2, 1), attention_mask=attention_mask)
    return type(output)(
        last_hidden_state=output.last_hidden_state[:1],
        pooler_output=output.pooler_output[:1],
    )


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    encoder = pipe.text_encoder
    encoder.forward = partial(encode_prompt, encoder.forward)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
