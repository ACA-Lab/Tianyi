"""Prepare the frozen LOVEU cases and score the edited videos."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from PIL import Image
from torch.hub import download_url_to_file, get_dir
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

OUTPUT = Path("/outputs")


def prepare(config, *, prompt_key="edit_instruction"):
    archive = Path(get_dir()) / "loveu-tgve-2023.zip"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(config["url"], str(archive), hash_prefix=config["sha256"])
    inputs = OUTPUT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    requests = []
    with ZipFile(archive) as source:
        for sample in config["samples"]:
            sample_id = sample["sample_id"]
            video = inputs / f"{sample_id}.mp4"
            data = source.read(sample["source_member"])
            if hashlib.sha256(data).hexdigest() != sample["source_video_sha256"]:
                raise ValueError(f"Source video checksum changed for {sample_id}")
            video.write_bytes(data)
            requests.append(
                {
                    "video": str(video),
                    "prompt": sample[prompt_key],
                    "seed": sample["seed"],
                    "frame_limit": sample.get("frame_limit", 17),
                    "output": str(OUTPUT / "videos" / video.name),
                }
            )
    (OUTPUT / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def read_frames(video):
    frame_count = int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(video),
            ],
            text=True,
        ).strip()
    )
    positions = [round(index * (frame_count - 1) / 7) for index in range(8)]
    select = "+".join(f"eq(n\\,{position})" for position in positions)
    with TemporaryDirectory() as path:
        directory = Path(path)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video),
                "-vf",
                f"select={select}",
                "-vsync",
                "0",
                "-q:v",
                "2",
                str(directory / "frame%02d.jpg"),
            ],
            check=True,
        )
        frames = []
        for filename in sorted(directory.glob("frame*.jpg")):
            with Image.open(filename) as image:
                frames.append(image.convert("RGB"))
    if len(frames) != 8:
        raise ValueError(f"Expected eight frames in {video}, found {len(frames)}")
    return frames, positions


@torch.inference_mode()
def score(config, *, device="cuda"):
    source = config["clip"]
    model_id = source["repo_id"]
    revision = source["revision"]
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    model = (
        CLIPModel.from_pretrained(model_id, revision=revision, use_safetensors=True)
        .to(device)
        .eval()
    )
    results = []
    for sample in config["samples"]:
        sample_id = sample["sample_id"]
        frames, positions = read_frames(OUTPUT / "videos" / f"{sample_id}.mp4")
        caption = sample["official_target_caption"]
        text = processor(
            text=[caption], return_tensors="pt", padding=True, truncation=True
        ).to(device)
        pixels = processor(images=frames, return_tensors="pt").to(device)
        te = normalize(model.get_text_features(**text), dim=-1)
        ie = normalize(model.get_image_features(**pixels), dim=-1)
        alignment = (ie @ te.T).squeeze(-1).float().cpu().tolist()
        adjacent = (ie[:-1] * ie[1:]).sum(-1).float().cpu().tolist()
        results.append(
            {
                "sample_id": sample_id,
                "caption": caption,
                "positions": positions,
                "per_frame_text_cosine": alignment,
                "mean_frame_text_cosine": mean(alignment),
                "mean_adjacent_frame_clip_cosine": mean(adjacent),
            }
        )
    (OUTPUT / "per_case.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results)
    )
    summary = {
        "sample_count": len(results),
        "frames_per_video": 8,
        "mean_frame_text_cosine": mean(
            row["mean_frame_text_cosine"] for row in results
        ),
        "mean_adjacent_frame_clip_cosine": mean(
            row["mean_adjacent_frame_clip_cosine"] for row in results
        ),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    config = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    if parser.parse_args().stage == "prepare":
        prepare(config)
    else:
        score(config, device=device)


if __name__ == "__main__":
    main()
