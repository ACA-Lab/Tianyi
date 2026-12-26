"""Reconstruct a masked span with T5 v1.1 XXL."""

from pathlib import Path

from transformers import AutoModelForSeq2SeqLM

from tianyi.models.t5_denoising import load_checkpoint, main


def load(device="cuda"):
    return load_checkpoint(
        Path(__file__).with_name("config.json"), AutoModelForSeq2SeqLM, device=device
    )


if __name__ == "__main__":
    main(load)
