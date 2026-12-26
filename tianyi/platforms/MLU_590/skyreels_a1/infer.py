"""Animate a portrait using the facial motion in a driving video."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

REPO = "Skywork/SkyReels-A1"
REVISION = "6cee256d5ea38dbbe87ff026566c95b6401d3124"
FACE_MODELS = "eval/face_encoder"
SOURCE = Path("/opt/tianyi/skyreels-a1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--driving-video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    snapshot = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=[
                "model_index.json",
                "pose_guider/*",
                "scheduler/*",
                "siglip-so400m-patch14-384/*",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
                "extra_models/FLAME/*",
                "extra_models/mediapipe/*",
                "extra_models/smirk/*",
                f"{FACE_MODELS}/detection_Resnet50_Final.pth",
                f"{FACE_MODELS}/parsing_parsenet.pth",
                f"{FACE_MODELS}/models/buffalo_l/*.onnx",
            ],
        )
    )
    with TemporaryDirectory(prefix="skyreels-a1-") as directory:
        work = Path(directory)
        models = work / "pretrained_models"
        models.mkdir()
        (models / "SkyReels-A1-5B").symlink_to(snapshot, target_is_directory=True)
        for name in ("FLAME", "mediapipe", "smirk"):
            (models / name).symlink_to(
                snapshot / "extra_models" / name, target_is_directory=True
            )
        generated = work / "outputs"
        subprocess.run(
            [
                sys.executable,
                SOURCE / "inference.py",
                "--image_path",
                args.reference.resolve(),
                "--driving_video_path",
                args.driving_video.resolve(),
                "--output_path",
                generated,
                "--seed",
                str(args.seed),
                "--face-weights",
                snapshot / FACE_MODELS,
            ],
            cwd=work,
            check=True,
        )
        (video,) = generated.glob("*_output.mp4")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video, args.output)


if __name__ == "__main__":
    main()
