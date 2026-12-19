"""Animate a portrait with Sonic using the pinned Sonic and SVD-XT weights."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/sonic")


def checkpoints(root):
    sonic = Path(
        snapshot_download(
            "LeonJoe13/Sonic",
            revision="3526dc3646480c0ac3f34cada466a88c4771e462",
            allow_patterns=["Sonic/*.pth", "RIFE/flownet.pkl", "yoloface_v5m.pt"],
        )
    )
    for name in ("Sonic", "RIFE", "yoloface_v5m.pt"):
        (root / name).symlink_to(sonic / name)
    for name, repo, revision, patterns in (
        (
            "stable-video-diffusion-img2vid-xt",
            "stabilityai/stable-video-diffusion-img2vid-xt",
            "9e43909513c6714f1bc78bcb44d96e733cd242aa",
            [
                "*/config.json",
                "scheduler/scheduler_config.json",
                "*/*.fp16.safetensors",
            ],
        ),
        (
            "whisper-tiny",
            "openai/whisper-tiny",
            "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
            ["*.json", "model.safetensors"],
        ),
    ):
        path = snapshot_download(repo, revision=revision, allow_patterns=patterns)
        (root / name).symlink_to(path, target_is_directory=True)


def generate(requests, work):
    app = work / "app"
    shutil.copytree(SOURCE / "runtime", app)
    cache = app / "checkpoints"
    cache.mkdir()
    checkpoints(cache)
    sys.path.insert(0, str(app))
    from sonic import Sonic

    model = Sonic(device_id=0, enable_interpolate_frame=True)
    for index, request in enumerate(requests):
        sample = work / str(index)
        sample.mkdir()
        image = sample / ("image" + Path(request["image"]).suffix)
        audio = sample / ("audio" + Path(request["audio"]).suffix)
        image.symlink_to(Path(request["image"]).resolve())
        audio.symlink_to(Path(request["audio"]).resolve())
        if model.preprocess(str(image), expand_ratio=0.5)["face_num"] < 1:
            raise ValueError(f"No face detected in {request['image']}")
        video = sample / "generated.mp4"
        model.process(
            str(image),
            str(audio),
            str(video),
            min_resolution=512,
            inference_steps=25,
            dynamic_scale=1.0,
            seed=request["seed"],
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(video, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image")
    mode.add_argument("--requests", type=Path)
    parser.add_argument("--audio")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.audio is None or args.output is None:
            parser.error("--image requires --audio and --output")
        requests = [
            dict(image=args.image, audio=args.audio, seed=args.seed, output=args.output)
        ]
    with TemporaryDirectory(prefix="sonic-") as directory:
        generate(requests, Path(directory))


if __name__ == "__main__":
    main()
