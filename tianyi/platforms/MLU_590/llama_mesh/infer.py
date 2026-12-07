"""Score a text continuation with LLaMA-Mesh on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
CONFIG = Path(__file__).resolve().parents[3] / "models" / "llama_mesh" / "config.json"


def load():
    from transformers import AutoModelForCausalLM

    from tianyi.models.continuation_likelihood import load_checkpoint

    set_precision()
    return load_checkpoint(CONFIG, AutoModelForCausalLM, DEVICE)


if __name__ == "__main__":
    from tianyi.models.continuation_likelihood import main

    main(load, DEVICE)
