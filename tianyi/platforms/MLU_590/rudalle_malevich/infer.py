"""Generate a 512 × 512 image with ruDALL-E Malevich on MLU590."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.models.rudalle_malevich import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.rudalle_malevich.sampling import exponential


def load_pipeline(config):
    set_precision()
    pipeline = infer.load_pipeline(config, device="mlu:0")
    from rudalle.dalle import fp16

    # The author's FP16 wrapper checks tensor classes on each forward pass.
    fp16.FLOAT_TYPES += (torch.mlu.FloatTensor,)
    fp16.HALF_TYPES += (torch.mlu.HalfTensor,)
    return pipeline


@torch.inference_mode()
def generate_image(pipeline, prompt, *, seed, **sampling):
    torch.mlu.manual_seed_all(seed)
    native = torch.multinomial
    steps = iter(range(1024))

    def draw(probs, num_samples):
        if probs.shape != (1, 8192) or probs.dtype != torch.float32 or num_samples != 1:
            raise ValueError("Expected one FP32 distribution over 8192 image tokens")
        # Advance the device RNG before choosing the token in A100 order.
        native(probs, num_samples)
        rates = exponential(seed, next(steps))
        token = np.argmax(probs.cpu().numpy()[0] / rates)
        return torch.tensor([[int(token)]], device=probs.device)

    with patch("torch.multinomial", draw):
        return infer.generate_image(pipeline, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
