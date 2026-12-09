"""Prepare Kiwi-Edit's LOVEU inputs and score every decoded output frame."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize
from torchvision.io import read_video
from transformers import AutoModel, AutoProcessor, CLIPModel

from evaluation.loveu_tgve import _benchmark as loveu


def prepare(config, fixtures):
    for row in fixtures["samples"]:
        row["frame_limit"] = config["frame_limits"][row["sample_id"]]
    loveu.prepare(fixtures, prompt_key="official_target_caption")


def videos(fixtures):
    for row in fixtures["samples"]:
        path = loveu.OUTPUT / "videos" / f"{row['sample_id']}.mp4"
        frames, _, _ = read_video(str(path), pts_unit="sec")
        yield row, [Image.fromarray(frame.numpy()) for frame in frames]


def score_pickscore(config, fixtures, device="cuda"):
    processor_source = config["pickscore_processor"]
    model_source = config["pickscore"]
    processor = AutoProcessor.from_pretrained(
        processor_source["repo_id"], revision=processor_source["revision"]
    )
    model = (
        AutoModel.from_pretrained(
            model_source["repo_id"], revision=model_source["revision"]
        )
        .to(device)
        .eval()
    )
    results = []
    for row, frames in videos(fixtures):
        text = processor(
            text=[row["official_target_caption"]],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)
        embedding = model.get_text_features(**text).float()
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        scale = model.logit_scale.exp().float()
        frame_scores = []
        for start in range(0, len(frames), 8):
            inputs = processor(
                images=frames[start : start + 8],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to(device)
            features = model.get_image_features(**inputs).float()
            features = features / features.norm(dim=-1, keepdim=True)
            frame_scores.extend((scale * (embedding @ features.T)[0]).cpu().tolist())
        results.append(
            {
                "sample_id": row["sample_id"],
                "pickscore": mean(frame_scores),
                "pickscore_per_frame": frame_scores,
            }
        )
    return results


def score_clip(config, fixtures, device="cuda"):
    source = config["clip"]
    processor = AutoProcessor.from_pretrained(
        source["repo_id"], revision=source["revision"]
    )
    model = (
        CLIPModel.from_pretrained(
            source["repo_id"], revision=source["revision"], use_safetensors=True
        )
        .to(device)
        .eval()
    )
    results = []
    for row, frames in videos(fixtures):
        frames = [frame.resize((480, 480)) for frame in frames]
        inputs = processor(
            text=[row["official_target_caption"]],
            images=frames,
            return_tensors="pt",
            padding=True,
        ).to(device)
        text_logit = float(model(**inputs).logits_per_image.float().mean().cpu())
        pixels = processor(images=frames, return_tensors="pt").to(device)
        features = normalize(model.get_image_features(**pixels).float(), dim=-1)
        similarity = (features @ features.T).cpu().numpy()
        count = len(frames)
        consistency = (
            float((similarity.sum() - np.trace(similarity)) / (count * (count - 1)))
            if count > 1
            else 1.0
        )
        results.append(
            {
                "clip_text_raw_logit": text_logit,
                "clip_frame_mean_offdiag_cosine": consistency,
            }
        )
    return results


@torch.inference_mode()
def score(config, fixtures, device="cuda"):
    picked = score_pickscore(config, fixtures, device)
    clip = score_clip(config, fixtures, device)
    samples = [{**a, **b} for a, b in zip(picked, clip, strict=True)]
    metrics = (
        "pickscore",
        "clip_text_raw_logit",
        "clip_frame_mean_offdiag_cosine",
    )
    result = {
        "sample_count": len(samples),
        "mean_per_video": {
            metric: mean(row[metric] for row in samples) for metric in metrics
        },
        "samples": samples,
    }
    (loveu.OUTPUT / "scores.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    fixtures = json.loads(Path(loveu.__file__).with_name("fixtures.json").read_text())
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(config, fixtures)
    else:
        score(config, fixtures, args.device)
