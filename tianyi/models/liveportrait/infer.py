"""Animate a LivePortrait source image or video on one CUDA GPU."""

import argparse
import random
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from src.config.argument_config import ArgumentConfig
from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig
from src.live_portrait_pipeline import LivePortraitPipeline

MODEL_REPO = "KlingTeam/LivePortrait"
MODEL_REVISION = "82a4fa6735ca58432b6ce39301b4b9ee066dea47"


def load_pipeline(args):
    root = Path(
        snapshot_download(
            MODEL_REPO,
            revision=MODEL_REVISION,
            allow_patterns=["liveportrait/**", "insightface/models/buffalo_l/*.onnx"],
        )
    )
    model_dir = root / "liveportrait"
    inference = InferenceConfig(
        **{
            f.name: getattr(args, f.name)
            for f in fields(InferenceConfig)
            if hasattr(args, f.name)
        }
    )
    inference.checkpoint_F = str(
        model_dir / "base_models/appearance_feature_extractor.pth"
    )
    inference.checkpoint_M = str(model_dir / "base_models/motion_extractor.pth")
    inference.checkpoint_G = str(model_dir / "base_models/spade_generator.pth")
    inference.checkpoint_W = str(model_dir / "base_models/warping_module.pth")
    inference.checkpoint_S = str(
        model_dir / "retargeting_models/stitching_retargeting_module.pth"
    )
    crop = CropConfig(
        **{
            f.name: getattr(args, f.name)
            for f in fields(CropConfig)
            if hasattr(args, f.name)
        },
        insightface_root=str(root / "insightface"),
        landmark_ckpt_path=str(model_dir / "landmark.onnx"),
    )
    return LivePortraitPipeline(inference_cfg=inference, crop_cfg=crop)


def main(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--driving",
        required=True,
        type=Path,
        help="Driving video or a trusted upstream motion template",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    args = ArgumentConfig(
        source=str(options.source),
        driving=str(options.driving),
        output_dir=str(options.output_dir),
    )
    load_pipeline(args).execute(args)


if __name__ == "__main__":
    main()
