"""Generate LAMP camera motion tags on MLU590."""

from itertools import count
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.lamp_qwen25_vl.sampling import select_token
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_model():
    prepare_runtime()
    from tianyi.models.lamp_qwen25_vl.infer import load_model as load_planner

    return load_planner(device="mlu:0")


def generate(model_bundle, prompt, seed):
    from tianyi.models.lamp_qwen25_vl.infer import generate as plan

    native = torch.multinomial
    steps = count()

    def sample(probs, num_samples, **kwargs):
        # Advance the MLU generator before replaying the CUDA exponential draw.
        result = native(probs, num_samples, **kwargs)
        if result.shape != (1, 1):
            raise ValueError("LAMP samples one camera tag token at a time")
        row = probs[0].detach().cpu()
        indices = row.nonzero().flatten()
        candidates = zip(indices.tolist(), row[indices].tolist(), strict=True)
        return result.fill_(select_token(seed, next(steps), candidates))

    with patch.object(torch, "multinomial", sample):
        return plan(model_bundle, prompt, seed)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.lamp_qwen25_vl.infer import main

    main(load_model, generate)
