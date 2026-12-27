"""Score eight frames per LOVEU video with CLIP on the CPU."""

import json
from pathlib import Path

import av
import imageio_ffmpeg
import torch

from evaluation.loveu_tgve._benchmark import read_frames, score


def frames(video):
    with av.open(str(video)) as movie:
        count = movie.streams.video[0].frames
    if count != 17:
        raise ValueError(f"Expected 17 frames in {video}, found {count}")
    return read_frames(video, frame_count=count, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())


if __name__ == "__main__":
    torch.set_num_threads(6)
    config = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    clip = config["clip"]
    clip["pretrained_model_name_or_path"] = clip.pop("repo_id")
    score(config, device="cpu", reader=frames)
