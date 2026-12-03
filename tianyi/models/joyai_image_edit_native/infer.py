"""Run JoyAI's native four-rank A100 image-editing generator."""

import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli

SOURCE = Path("/opt/tianyi/joyai-image")


def load_pipeline(config):
    return snapshot_download(
        **config["model"],
        allow_patterns=[
            "transformer/transformer.pth",
            "vae/Wan2.1_VAE.pth",
            "JoyAI-Image-Und/*",
        ],
    )


def edit(weights, request, sampling):
    output = Path(request["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=4",
            "--master_addr=127.0.0.1",
            "--master_port=29541",
            str(SOURCE / "inference.py"),
            "--ckpt-root",
            weights,
            "--config",
            str(SOURCE / "infer_config_fsdp.py"),
            "--prompt",
            request["prompt"],
            "--image",
            str(Path(request["image"]).resolve()),
            "--output",
            str(output),
            "--seed",
            str(request["seed"]),
            "--steps",
            str(sampling["steps"]),
            "--guidance-scale",
            str(sampling["guidance_scale"]),
            "--basesize",
            str(sampling["basesize"]),
            "--hsdp-shard-dim",
            "4",
        ],
        env={**os.environ, "JOYAI_CHECKPOINT": weights, "HF_HUB_OFFLINE": "1"},
        check=True,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
