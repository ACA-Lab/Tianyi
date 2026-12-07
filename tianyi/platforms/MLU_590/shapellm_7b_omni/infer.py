"""Score a text continuation with ShapeLLM 7B Omni on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
CONFIG = (
    Path(__file__).resolve().parents[3] / "models" / "shapellm_7b_omni" / "config.json"
)


def load():
    from transformers import Qwen2_5_VLForConditionalGeneration

    from tianyi.models.continuation_likelihood import load_checkpoint

    set_precision()
    return load_checkpoint(CONFIG, Qwen2_5_VLForConditionalGeneration, DEVICE)


if __name__ == "__main__":
    from tianyi.models.continuation_likelihood import main

    main(load, DEVICE)
