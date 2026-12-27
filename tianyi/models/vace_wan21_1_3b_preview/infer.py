"""Generate a subject-conditioned video with VACE-Wan2.1-1.3B-Preview."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from models.wan import WanVace
from models.wan.configs import SIZE_CONFIGS, WAN_CONFIGS
from torchvision.utils import make_grid

from tianyi.models.video_diffusion import read_requests, write_video


def native_frames(video):
    for frame in video.unbind(dim=1):
        pixels = make_grid(frame[None], nrow=1, normalize=True, value_range=(-1, 1))
        yield (pixels * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def main(device=torch.device("cuda:0")):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = WanVace(
        config=WAN_CONFIGS["vace-1.3B"],
        checkpoint_dir=snapshot_download(**config["checkpoint"]),
        device_id=0,
    )
    size = SIZE_CONFIGS["480p"]
    options = config["sampling"]
    for row in requests:
        video, mask, refs = model.prepare_source(
            [None],
            [None],
            [[str(row["image"])]],
            options["frame_num"],
            size,
            device,
        )
        result = model.generate(
            row["prompt"], video, mask, refs, size=size, seed=row["seed"], **options
        )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(native_frames(result), output, fps=config["fps"])


if __name__ == "__main__":
    main()
