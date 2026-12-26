"""Run Lucy-Edit-Dev and score the frozen 100-video FiVE-Bench subset."""

import argparse
import csv
import gc
import json
import math
import shutil
import subprocess
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from evaluation.zip_members import file_hash
from tianyi.models.lucy_edit_dev.infer import CONFIG, edit_video, load_pipeline

FIXTURE = json.loads(Path(__file__).with_name("fixtures.json").read_text())
METRICS = (
    "psnr_unedit_part",
    "mse_unedit_part",
    "ssim_unedit_part",
    "clip_similarity_target_image",
    "clip_similarity_target_image_edit_part",
)
FRAME_STRIDE = 8


def dataset_file(filename):
    return hf_hub_download(**FIXTURE["dataset"], filename=filename)


def load_samples():
    annotations = []
    for category in range(1, 7):
        path = Path(dataset_file(f"edit_prompt/edit{category}_FiVE.json"))
        annotations.extend(json.loads(path.read_text()))
    for index, fixture in enumerate(FIXTURE["samples"]):
        row = annotations[fixture["global_position"]]
        for key in ("video_name", "editing_type_id"):
            if str(row[key]) != str(fixture[key]):
                raise ValueError(f"FiVE annotation mismatch for sample {index}.")
        yield {**row, **fixture, "index": index}


def generate(samples, predictions, device="cuda"):
    pipeline = load_pipeline(device)
    with ZipFile(dataset_file("videos.zip")) as videos, TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.mp4"
        for sample in samples:
            index = sample["index"]
            member = f"videos/{sample['video_name']}.mp4"
            with videos.open(member) as stream, source.open("wb") as output:
                shutil.copyfileobj(stream, output)
            if file_hash(source) != sample["source_video_sha256"]:
                raise ValueError(f"FiVE source video mismatch for {member}.")
            edit_video(
                pipeline,
                source,
                sample["target_prompt"],
                sample["negative_prompt"],
                42 + index,
                predictions / f"{index:03d}.mp4",
                CONFIG["fps"],
            )
    del pipeline
    gc.collect()
    torch.get_device_module(torch.device(device)).empty_cache()


def frame_pairs(prediction, name, images, masks, source_members):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(prediction),
                str(root / "%05d.jpg"),
            ],
            check=True,
        )
        targets = sorted(root.glob("*.jpg"))[::FRAME_STRIDE]
        if not targets:
            raise ValueError(f"No decoded frames for {prediction}.")
        for source, target in zip(source_members[::FRAME_STRIDE], targets):
            mask = f"bmasks/{name}/{Path(source).name}"
            with (
                images.open(source) as image_stream,
                masks.open(mask) as mask_stream,
                Image.open(image_stream) as original,
                Image.open(mask_stream) as edit_mask,
                Image.open(target) as generated,
            ):
                yield (
                    np.array(original),
                    np.array(generated.resize(original.size)),
                    (np.array(edit_mask) > 0)[:, :, None],
                )


def score_video(frames, prompt, metrics, device):
    psnr, mse, ssim, clip = metrics
    scores = {metric: [] for metric in METRICS}
    for source, target, edited in frames:
        output = torch.from_numpy(target).permute(2, 0, 1).to(device)
        scores[METRICS[3]].append(clip(output, prompt).item())
        if edited.any():
            edited_output = (
                torch.from_numpy(target * edited).permute(2, 0, 1).to(device)
            )
            scores[METRICS[4]].append(clip(edited_output, prompt).item())
        unedited = ~edited
        if unedited.any():
            source, target = (
                torch.from_numpy((image.astype(np.float32) / 255) * unedited)
                .permute(2, 0, 1)
                .to(device)
                for image in (source, target)
            )
            scores[METRICS[0]].append(psnr(source[None], target[None]).item())
            scores[METRICS[1]].append(
                mse(source.contiguous(), target.contiguous()).item()
            )
            scores[METRICS[2]].append(
                ssim(source[None].to(ssim.device), target[None].to(ssim.device)).item()
            )
    return {
        metric: mean(valid)
        if (valid := [value for value in values if not math.isnan(value)])
        else math.nan
        for metric, values in scores.items()
    }


@torch.inference_mode()
def evaluate(samples, predictions, output, device, *, ssim_device=None):
    from torchmetrics.image import (
        PeakSignalNoiseRatio,
        StructuralSimilarityIndexMeasure,
    )
    from torchmetrics.multimodal import CLIPScore
    from torchmetrics.regression import MeanSquaredError

    clip_dir = snapshot_download(
        **FIXTURE["clip"], ignore_patterns=["*.h5", "*.msgpack", "*.ot"]
    )
    metrics = (
        PeakSignalNoiseRatio(data_range=1.0).to(device),
        MeanSquaredError().to(device),
        StructuralSimilarityIndexMeasure(data_range=1.0).to(ssim_device or device),
        CLIPScore(clip_dir).to(device),
    )
    records = []
    with (
        ZipFile(dataset_file("images.zip")) as images,
        ZipFile(dataset_file("bmasks.zip")) as masks,
    ):
        members = sorted(images.namelist())
        for sample in samples:
            index = sample["index"]
            name = sample["video_name"]
            source = [
                path
                for path in members
                if path.startswith(f"images/{name}/")
                and path.endswith((".jpg", ".jpeg", ".png"))
            ]
            if not source:
                raise ValueError(f"No FiVE source frames for {name}.")
            frames = frame_pairs(
                predictions / f"{index:03d}.mp4", name, images, masks, source
            )
            prompt = sample["target_prompt"].replace("[", "").replace("]", "")
            records.append(
                {
                    "index": index,
                    "video_name": name,
                    **score_video(frames, prompt, metrics, device),
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("index", "video_name", *METRICS))
        writer.writeheader()
        writer.writerows(records)
    result = {
        metric: mean(row[metric] for row in records if not math.isnan(row[metric]))
        for metric in METRICS
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


def main(*, default_device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Score existing 000.mp4 through 099.mp4."
    )
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args()
    samples = list(load_samples())
    predictions = args.predictions or args.output / "videos"
    if args.predictions is None:
        generate(samples, predictions)
    evaluate(samples, predictions, args.output, args.device)


if __name__ == "__main__":
    main()
