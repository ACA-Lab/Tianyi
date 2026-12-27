"""Run a Video-As-Prompt pipeline with its published motion demonstration."""

import json
import random
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def run_cli(config_path, load_pipeline, *, device_type="cuda"):
    rows = read_requests(__doc__, image_conditioned=True)
    import numpy as np
    import torch
    from diffusers.utils import export_to_video, load_video
    from huggingface_hub import snapshot_download
    from PIL import Image
    from torch.hub import download_url_to_file, get_dir

    config = json.loads(config_path.read_text())
    reference = config["motion_reference"]
    path = (
        Path(get_dir())
        / "video-as-prompt"
        / reference["sha256"]
        / Path(reference["url"]).name
    )
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(
            reference["url"], str(path), hash_prefix=reference["sha256"]
        )
    pipe = load_pipeline(snapshot_download(**config["checkpoint"]))
    video = load_video(str(path))
    indices = torch.linspace(0, len(video) - 1, config["sampling"]["num_frames"]).long()
    frames = [video[i] for i in indices.tolist()]
    for row in rows:
        seed = row["seed"]
        torch.manual_seed(seed)
        getattr(torch, device_type).manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)
        with Image.open(row["image"]) as image:
            generated = pipe(
                image=image.convert("RGB"),
                ref_videos=[frames],
                prompt=row["prompt"],
                prompt_mot_ref=[reference["description"]],
                **config["sampling"],
            ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(generated, str(output), fps=config["fps"])
