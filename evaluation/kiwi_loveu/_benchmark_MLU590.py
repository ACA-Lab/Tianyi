"""Prepare Kiwi's LOVEU inputs and compute the archived PickScore protocol."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from evaluation.loveu_tgve import _benchmark as loveu


def prepare(config, fixtures):
    for sample in fixtures["samples"]:
        sample["frame_limit"] = config["videos"][sample["sample_id"]]["frames"]
    loveu.prepare(fixtures, prompt_key="official_target_caption")


def score(config, fixtures):
    import torch
    from PIL import Image
    from torchvision.io import read_video
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        **config["pickscore_processor"], use_fast=False
    )
    model = (
        AutoModel.from_pretrained(**config["pickscore"], use_safetensors=False)
        .cpu()
        .eval()
    )
    samples = []
    with torch.inference_mode():
        scale = model.logit_scale.exp().float()
        for row in fixtures["samples"]:
            sample_id = row["sample_id"]
            path = loveu.OUTPUT / "videos" / f"{sample_id}.mp4"
            video, _, info = read_video(str(path), pts_unit="sec")
            expected = config["videos"][sample_id]
            if (
                tuple(video.shape) != (expected["frames"], 480, 480, 3)
                or info.get("video_fps") != expected["fps"]
            ):
                raise ValueError(f"Unexpected frame count, resolution or FPS in {path}")
            text = processor(
                text=[row["official_target_caption"]],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            embedding = model.get_text_features(**text).float()
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            scores = []
            for batch in video.split(8):
                frames = [Image.fromarray(frame.numpy()) for frame in batch]
                inputs = processor(
                    images=frames,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                )
                features = model.get_image_features(**inputs).float()
                features = features / features.norm(dim=-1, keepdim=True)
                scores.extend((scale * (embedding @ features.T)[0]).tolist())
            if len(scores) != expected["frames"] or not all(map(isfinite, scores)):
                raise ValueError(f"Expected one finite PickScore per frame in {path}")
            samples.append(
                {
                    "sample_id": sample_id,
                    "pickscore": mean(scores),
                    "pickscore_per_frame": scores,
                }
            )
    metrics = {
        "sample_count": len(samples),
        "frame_count": sum(len(row["pickscore_per_frame"]) for row in samples),
        "mean_per_video": {"pickscore": mean(row["pickscore"] for row in samples)},
        "samples": samples,
    }
    (loveu.OUTPUT / "scores.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config_MLU590.json").read_text())
    fixtures = json.loads(Path(loveu.__file__).with_name("fixtures.json").read_text())
    action = prepare if args.stage == "prepare" else score
    action(config, fixtures)


if __name__ == "__main__":
    main()
