"""Generate images with QwenImage Rebalance V1 on MetaX C500."""

from pathlib import Path

from tianyi.models.qwen_image_rebalance_v1 import infer
from tianyi.models.text_to_image import run_cli


def generate(components, prompt, *, seed, **sampling):
    return infer.generate(*components, prompt, seed, sampling)


if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
