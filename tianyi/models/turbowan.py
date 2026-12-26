"""Run the TurboDiffusion author's Wan sampler for each frozen request."""

import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/turbodiffusion/src/turbodiffusion/inference")
WAN = {
    "repo_id": "Wan-AI/Wan2.1-T2V-1.3B",
    "revision": "37ec512624d61f7aa208f7ea8140a131f93afc9a",
    "allow_patterns": [
        "Wan2.1_VAE.pth",
        "models_t5_umt5-xxl-enc-bf16.pth",
        "google/umt5-xxl/*",
    ],
}


def run_cli(config_path, description, *, image_conditioned=False, source=SOURCE):
    requests = read_requests(description, image_conditioned=image_conditioned)
    config = json.loads(config_path.read_text())
    base = Path(snapshot_download(**WAN))
    command = [sys.executable, source / config["entrypoint"]]
    for flag, filename in config["checkpoints"].items():
        path = hf_hub_download(**config["model"], filename=filename)
        command.extend([flag, path])
    command.extend(
        [
            "--vae_path",
            base / "Wan2.1_VAE.pth",
            "--text_encoder_path",
            base / "models_t5_umt5-xxl-enc-bf16.pth",
            *config["arguments"],
        ]
    )
    for request in requests:
        output = Path(request["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        sample = [
            "--prompt",
            request["prompt"],
            "--seed",
            str(request["seed"]),
            "--save_path",
            output,
        ]
        if image_conditioned:
            sample.extend(["--image_path", Path(request["image"]).resolve()])
        # The upstream tokenizer opens google/umt5-xxl relative to this directory.
        subprocess.run([*command, *sample], cwd=base, check=True)
