"""Generate a subject-conditioned video with VACE-Wan2.1-1.3B-Preview."""

import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from models.wan import WanVace
from models.wan.configs import SIZE_CONFIGS, WAN_CONFIGS

from tianyi.models.vace_wan21_1_3b_preview.infer import native_frames
from tianyi.models.video_diffusion import read_requests, write_video


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "models/vace_wan21_1_3b_preview/config.json"
        ).read_text()
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = WanVace(
        config=WAN_CONFIGS["vace-1.3B"],
        checkpoint_dir=snapshot_download(**config["checkpoint"]),
        device_id=0,
    )
    device = torch.device("mlu:0")
    size = SIZE_CONFIGS["480p"]
    options = config["sampling"]
    for row in requests:
        video, mask, refs = model.prepare_source(
            [None], [None], [[str(row["image"])]], options["frame_num"], size, device
        )
        result = model.generate(
            row["prompt"], video, mask, refs, size=size, seed=row["seed"], **options
        )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(native_frames(result), output, fps=config["fps"])


if __name__ == "__main__":
    main()
