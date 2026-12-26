"""Measure watercolor prompt alignment and source consistency with CLIP ViT-L/14."""

import argparse
import io
import json
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

from evaluation.davis_video_vae.data import (
    input_clips,
    sampled_jpegs,
    validation_archive,
)


def decoded_frames(path):
    reader = cv2.VideoCapture(str(path))
    count = 0
    while reader.read()[0]:
        count += 1
    reader.release()
    return count


@torch.inference_mode()
def alignment(model, processor, source, output, prompts):
    images = processor(images=source + output, return_tensors="pt")
    texts = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
    result = model(
        pixel_values=images.pixel_values.to(model.device),
        input_ids=texts.input_ids.to(model.device),
        attention_mask=texts.attention_mask.to(model.device),
    )
    before, after = normalize(result.image_embeds, dim=-1).split(16)
    edit_text, source_text = normalize(result.text_embeds, dim=-1)
    return {
        "edit_text_cosine": (after @ edit_text).mean().item(),
        "source_text_cosine": (after @ source_text).mean().item(),
        "source_frame_cosine": (before * after).sum(-1).mean().item(),
    }


def main(model_package="tianyi.models", device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    inputs = list(input_clips())
    model = infer.load_model()
    results = []
    for index, (case, video) in enumerate(inputs):
        source, target = prompts[case]
        folder = infer.edit(
            model, video, source, target, 42 + index, args.output_dir / case
        )
        if decoded_frames(video) != 16 or decoded_frames(folder / "output.mp4") != 16:
            raise ValueError(f"{case} must have 16 decoded source and output frames")
        results.append(folder)
    del model
    checkpoint = infer.clip_checkpoint()
    clip = CLIPModel.from_pretrained(checkpoint).to(device).eval()
    processor = CLIPProcessor.from_pretrained(checkpoint)
    scores = []
    with (
        ZipFile(validation_archive()) as archive,
        (args.output_dir / "clips.jsonl").open("w") as stream,
    ):
        for (case, _), result in zip(inputs, results, strict=True):
            source = [
                Image.open(io.BytesIO(data)).convert("RGB")
                for data in sampled_jpegs(archive, case.split("_", 1)[1])
            ]
            output = [
                Image.open(path).convert("RGB")
                for path in sorted((result / "frames").glob("*.png"))
            ]
            source_prompt, edit_prompt = prompts[case]
            metrics = alignment(
                clip, processor, source, output, [edit_prompt, source_prompt]
            )
            scores.append(metrics)
            stream.write(json.dumps({"case": case, **metrics}) + "\n")
    means = {key: float(np.mean([row[key] for row in scores])) for key in scores[0]}
    summary = {"clips": len(scores), "frames": 16 * len(scores), **means}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
