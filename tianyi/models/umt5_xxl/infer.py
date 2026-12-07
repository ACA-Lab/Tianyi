"""Reconstruct a masked span with UMT5 XXL."""

from pathlib import Path

from transformers import UMT5ForConditionalGeneration

from tianyi.models.t5_denoising import load_checkpoint, main


def load(device="cuda"):
    return load_checkpoint(
        Path(__file__).with_name("config.json"),
        UMT5ForConditionalGeneration,
        device=device,
    )


if __name__ == "__main__":
    main(load)
