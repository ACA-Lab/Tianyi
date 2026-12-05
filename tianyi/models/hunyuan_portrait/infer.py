"""Animate a portrait with a driving video using HunyuanPortrait."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from huggingface_hub import hf_hub_download, snapshot_download

CHECKPOINTS = {
    "unet_checkpoint_path": "unet.pth",
    "pose_guider_checkpoint_path": "pose_guider.pth",
    "dino_checkpoint_path": "dino.pth",
    "image_proj_checkpoint_path": "image_proj.pth",
    "motion_expression_checkpoint_path": "expression.pth",
    "motion_pose_checkpoint_path": "headpose.pth",
    "motion_proj_checkpoint_path": "motion_proj.pth",
}


def face_checkpoints():
    detector = hf_hub_download(
        "LeonJoe13/Sonic",
        "yoloface_v5m.pt",
        revision="3526dc3646480c0ac3f34cada466a88c4771e462",
    )
    arcface = hf_hub_download(
        "FoivosPar/Arc2Face",
        "arcface.onnx",
        revision="da2f1e9aa3954dad093213acfc9ae75a68da6ffd",
    )
    return detector, arcface


def load_config():
    import inference as upstream
    from omegaconf import OmegaConf

    config_path = Path(upstream.__file__).with_name("config") / "hunyuan-portrait.yaml"
    config = OmegaConf.load(config_path)
    root = Path(
        snapshot_download(
            "tencent/HunyuanPortrait",
            revision="019a5cbfb5d6f512965e0bd43d222b30afb323e1",
            allow_patterns=list(CHECKPOINTS.values()),
        )
    )
    config.pretrained_model_name_or_path = snapshot_download(
        "stabilityai/stable-video-diffusion-img2vid-xt",
        revision="9e43909513c6714f1bc78bcb44d96e733cd242aa",
        allow_patterns=[
            "scheduler/scheduler_config.json",
            "unet/config.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    )
    config.det_path, config.arcface_model_path = face_checkpoints()
    for key, filename in CHECKPOINTS.items():
        config[key] = str(root / filename)
    return config


def generate(config, image, driver, output, seed):
    import inference as upstream

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        config.output_dir = scratch
        config.seed = seed
        upstream.main(
            config, SimpleNamespace(image_path=str(image), video_path=str(driver))
        )
        (cropped,) = Path(scratch).glob("*/cropped.mp4")
        full = cropped.with_name("full_resolution.mp4")
        full.replace(output / full.name)
        cropped.replace(output / cropped.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(load_config(), args.image, args.driver, args.output, args.seed)


if __name__ == "__main__":
    main()
