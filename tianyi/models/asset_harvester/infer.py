"""Reconstruct calibrated object views as a 3D Gaussian asset."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/asset-harvester")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from tianyi.models.modelscope_files import download_files

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    cradio = snapshot_download(**config["c_radio"])
    vae = download_files(**config["vae"])
    subprocess.run(
        [
            sys.executable,
            SOURCE / "run_inference.py",
            "--data_root",
            args.data_root.resolve(),
            "--output_dir",
            args.output_dir.resolve(),
            "--diffusion_checkpoint",
            checkpoint / "AH_multiview_diffusion.safetensors",
            "--lifting_checkpoint",
            checkpoint / "AH_tokengs_lifting.safetensors",
            "--num_steps",
            str(args.num_steps),
            "--seed",
            str(args.seed),
            "--precision",
            "bf16",
            "--offload_model_to_cpu",
        ],
        env={
            **os.environ,
            "ASSET_HARVESTER_C_RADIO": cradio,
            "ASSET_HARVESTER_VAE": str(vae),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
