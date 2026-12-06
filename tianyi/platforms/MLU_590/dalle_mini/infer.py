"""Generate images with DALL·E Mini on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from min_dalle import MinDalle

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.dalle_mini.weights import prepare_weights


def load_pipeline(config):
    return MinDalle(
        models_root=str(prepare_weights(config)),
        dtype=torch.float16,
        device="mlu:0",
        is_mega=False,
        is_reusable=True,
        is_verbose=False,
    )


@torch.inference_mode()
def generate(model, prompt, *, seed, condition_scale, temperature, top_k):
    return model.generate_image(
        text=prompt,
        seed=seed,
        grid_size=1,
        is_seamless=False,
        temperature=temperature,
        top_k=top_k,
        supercondition_factor=condition_scale,
        is_verbose=False,
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
