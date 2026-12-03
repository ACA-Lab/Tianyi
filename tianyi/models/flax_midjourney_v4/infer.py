"""Generate images with the FP32 Flax Midjourney v4 Diffusion checkpoint."""

import gc
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from diffusers import FlaxStableDiffusionPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli


class FlaxSampler:
    def __init__(self, pipeline, params):
        self.pipeline = pipeline
        self.params = params
        self.completed = 0

    def generate(self, prompt, *, seed, **sampling):
        with jax.default_device(jax.devices("gpu")[0]):
            result = self.pipeline(
                self.pipeline.prepare_inputs(prompt),
                self.params,
                prng_seed=jax.random.PRNGKey(seed),
                jit=False,
                **sampling,
            )
        pixels = (
            (np.asarray(result.images[0]).clip(0, 1) * 255).round().astype(np.uint8)
        )
        self.completed += 1
        if self.completed % 16 == 0:
            # The A100 run cleared compilation caches between batches of 16.
            del result
            jax.clear_caches()
            gc.collect()
        return Image.fromarray(pixels)


def load_pipeline(config):
    root = snapshot_download(**config["checkpoint"])
    with jax.default_device(jax.devices("gpu")[0]):
        pipeline, params = FlaxStableDiffusionPipeline.from_pretrained(
            root,
            dtype=jnp.float32,
            local_files_only=True,
            safety_checker=None,
            feature_extractor=None,
        )
    return FlaxSampler(pipeline, params)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=FlaxSampler.generate,
    )
