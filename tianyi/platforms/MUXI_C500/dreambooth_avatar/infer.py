"""Generate portraits with DreamBooth Avatar on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.dreambooth_avatar import infer


def encode_prompt(encode, encoder, prompt, device, *args, **kwargs):
    encoder.to("cpu")
    try:
        positive, negative = encode(prompt, torch.device("cpu"), *args, **kwargs)
    finally:
        encoder.to(device)
    return positive.to(device), negative.to(device) if negative is not None else None


def load_pipeline(config):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    pipe.encode_prompt = partial(encode_prompt, pipe.encode_prompt, pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
