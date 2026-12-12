"""Estimate a camera trajectory from an ordered sequence of RGB frames."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from demo import prepare_input
from dust3r.smpl_model import MEAN_PARAMS
from huggingface_hub import hf_hub_download
from src.dust3r.inference import inference_recurrent_lighter
from src.dust3r.model import ARCroco3DStereo


def predict(frames):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return estimate_poses(frames, "cuda")


def estimate_poses(frames, device):
    # Import after the model so the pose head can finish initializing.
    from dust3r.utils.camera import pose_encoding_to_camera

    torch.set_num_threads(4)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    mean_params = Path(MEAN_PARAMS)
    if not mean_params.exists():
        mean_params.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            config["mean_params"]["url"],
            str(mean_params),
            hash_prefix=config["mean_params"]["sha256"],
        )
    checkpoint = hf_hub_download(**config["checkpoint"])
    model = ARCroco3DStereo.from_pretrained(checkpoint).to(device).eval()
    views = prepare_input(
        [str(frame) for frame in frames],
        [True] * len(frames),
        512,
        revisit=1,
        update=True,
        img_res=model.mhmr_img_res,
        reset_interval=100,
    )
    with torch.inference_mode():
        output, _ = inference_recurrent_lighter(views, model, device, use_ttt3r=True)
    return np.stack(
        [
            pose_encoding_to_camera(row["camera_pose"].clone()).squeeze(0).cpu().numpy()
            for row in output["pred"][: len(frames)]
        ]
    )


def main(predict=predict):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, predict(args.frames))


if __name__ == "__main__":
    main()
