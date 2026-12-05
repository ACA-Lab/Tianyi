"""Generate speech-driven human–object interaction videos from a CoInteract CSV."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

AUTHOR = Path("/opt/tianyi/cointeract/source/batch_infer.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = snapshot_download(
        **config["base_model"],
        allow_patterns=[
            "diffusion_pytorch_model-*-of-00004.safetensors",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "Wan2.1_VAE.pth",
            "google/umt5-xxl/*",
        ],
    )
    audio = snapshot_download(
        **config["audio_encoder"], allow_patterns=["*.json", "pytorch_model.bin"]
    )
    checkpoint = hf_hub_download(**config["checkpoint"])
    sampling = [
        value
        for key, setting in config["sampling"].items()
        for value in (f"--{key}", str(setting))
    ]
    subprocess.run(
        [
            sys.executable,
            AUTHOR,
            "--base_model_path",
            base,
            "--audio_encoder_path",
            audio,
            "--lora_path",
            checkpoint,
            "--csv_path",
            args.csv,
            "--data_base_path",
            args.data_dir,
            "--output_dir",
            args.output_dir,
            *sampling,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
