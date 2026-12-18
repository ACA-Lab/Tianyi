"""Animate a portrait with SkyReels V3 A2V on MetaX C500."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from skyreels_v3.configs import WAN_CONFIGS
from skyreels_v3.pipelines import TalkingAvatarPipeline

from tianyi.models.skyreels_v3_a2v import infer
from tianyi.models.video_diffusion import parse_video_requests
from tianyi.platforms.MUXI_C500.video_screen import VideoScreen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    if args.requests is None and args.audio is None:
        parser.error("--prompt requires --audio")

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    screen = VideoScreen()
    for image in {row["image"] for row in requests}:
        screen.check(image, expected_frames=1)
    checkpoint = snapshot_download(**config["checkpoint"])
    torch.backends.cudnn.deterministic = True
    pipe = TalkingAvatarPipeline(
        config=WAN_CONFIGS["talking-avatar-19B"],
        model_path=checkpoint,
        device_id=0,
        rank=0,
        use_usp=False,
        offload=True,
        low_vram=True,
    )
    for row in requests:
        output = Path(row["output"])
        with TemporaryDirectory(prefix="skyreels-a2v-") as directory:
            work = Path(directory)
            video = work / "muxed.mp4"
            infer.generate(pipe, checkpoint, {**row, "output": video}, config, work)
            screen.check(video, expected_frames=45)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(video, output)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
