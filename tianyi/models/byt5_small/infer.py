"""Reconstruct a masked span with ByT5 Small."""

from pathlib import Path

from transformers import AutoModelForSeq2SeqLM

from tianyi.models.t5_denoising import load_checkpoint, main


def load():
    return load_checkpoint(
        Path(__file__).with_name("config.json"), AutoModelForSeq2SeqLM
    )


if __name__ == "__main__":
    main(load, max_new_tokens=28)
