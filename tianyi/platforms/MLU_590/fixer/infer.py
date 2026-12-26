"""Remove reconstruction artifacts with NVIDIA Fixer on MLU590."""

from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path

import torch

from tianyi.models.fixer.infer import configure_checkpoint, download_checkpoint, restore
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

WEIGHTS = {
    "base/model_fast_tokenizer.pt": "a0b2d0c993e88b818bf8e389dce14d58ac901be7092a72b4adf79ca065bd6742",
    "base/tokenizer_fast.pth": "6a667c56e9f04022a90966e8715935a83e2cd1ecf8a433db6b1e3ce56ae40282",
    "pretrained/pretrained_fixer.pkl": "9d37e016764ca991d1b2b75cd2893564b2a3a57ba5d8363442e5cb2ea37cd079",
}


def load_checkpoint(config):
    checkpoint = download_checkpoint(config)
    root = checkpoint.parents[1]
    for name, digest in WEIGHTS.items():
        with (root / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Fixer checkpoint checksum mismatch: {name}")
    return checkpoint


def restore_case(checkpoint, request, sampling):
    set_precision()
    torch.set_num_threads(8)
    configure_checkpoint(checkpoint.parents[1])
    restore(checkpoint, request, sampling, device="mlu:0")


def run_case(checkpoint, request, sampling):
    # Each reference run starts a fresh process before setting its seed and loading the model.
    process = get_context("spawn").Process(
        target=restore_case, args=(checkpoint, request, sampling)
    )
    process.start()
    process.join()
    if process.exitcode:
        raise RuntimeError(
            f"Fixer failed for {request['image']} (exit {process.exitcode})"
        )


if __name__ == "__main__":
    run_cli(
        load_checkpoint,
        run_case,
        Path(__file__).resolve().parents[3] / "models/fixer/config.json",
        __doc__,
        prompt_required=False,
    )
