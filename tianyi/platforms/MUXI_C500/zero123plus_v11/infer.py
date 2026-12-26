"""Generate six views with Zero123++ v1.1 on MetaX C500."""

from copy import deepcopy

import torch

from tianyi.models.zero123plus_v11.infer import load_pipeline, main


def load_model(checkpoint):
    pipe = load_pipeline(checkpoint)
    # The validated FP16 CLIP inference uses six CPU threads.
    torch.set_num_threads(6)
    text_encoder = deepcopy(pipe.text_encoder).cpu()

    def encode_text(input_ids, attention_mask=None):
        mask = attention_mask.cpu() if attention_mask is not None else None
        result = text_encoder(input_ids.cpu(), attention_mask=mask)
        result["last_hidden_state"] = result.last_hidden_state.to(input_ids.device)
        return result

    pipe.text_encoder.forward = encode_text
    return pipe


if __name__ == "__main__":
    main(load_model)
