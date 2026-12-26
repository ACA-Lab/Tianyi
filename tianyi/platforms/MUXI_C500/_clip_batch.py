"""Use two CLIP rows for a single prompt on MetaX C500."""

from functools import partial


def _encode_prompt(encode, input_ids, attention_mask=None):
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


def duplicate_single_clip_input(encoder):
    encoder.forward = partial(_encode_prompt, encoder.forward)
