import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from merlin.models.build import MerlinArchitecture
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
)
from torch.nn.functional import pad

REPO_ID = "stanfordmimi/Merlin"
REVISION = "8789c761787c7686e45c7bc95036adb804c1cfa0"
CHECKPOINT = "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"
ROI = (224, 224, 160)


def preprocessing(include_mask=False):
    keys = ("image", "mask") if include_mask else ("image",)
    return Compose(
        [
            LoadImaged(keys),
            EnsureChannelFirstd(keys),
            Orientationd(keys, axcodes="RAS"),
            Spacingd(
                keys,
                pixdim=(1.5, 1.5, 3.0),
                mode=("bilinear", "nearest") if include_mask else "bilinear",
            ),
            ScaleIntensityRanged(
                "image", a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True
            ),
        ]
    )


def centered_crop(image, center):
    padding = [max(0, size - length) for length, size in zip(image.shape[1:], ROI)]
    widths = [(extra // 2, extra - extra // 2) for extra in padding]
    padded = pad(image[0], tuple(value for pair in reversed(widths) for value in pair))
    starts = [
        max(0, min(coordinate + before - size // 2, length - size))
        for coordinate, (before, _), size, length in zip(
            center, widths, ROI, padded.shape
        )
    ]
    region = tuple(slice(start, start + size) for start, size in zip(starts, ROI))
    return padded[region].contiguous()[None, None]


def load_model(device="cuda:0"):
    checkpoint = hf_hub_download(REPO_ID, CHECKPOINT, revision=REVISION)
    model = MerlinArchitecture()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def encode_prompts(model, prompts):
    features = model.encode_text(prompts)
    return features / features.norm(dim=-1, keepdim=True)


@torch.inference_mode()
def similarities(model, crop, text_features):
    embedding, _ = model.encode_image(
        crop.to(device=text_features.device, dtype=torch.float32)
    )
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    scores = (embedding @ text_features.T)[0]
    if not torch.isfinite(scores).all():
        raise ValueError("Merlin produced a non-finite similarity")
    return scores.tolist()


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(
        description="Compare a CT crop with text prompts using Merlin."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument(
        "--center",
        metavar=("X", "Y", "Z"),
        nargs=3,
        type=int,
        help="Crop center in the resampled RAS voxel grid.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    image = preprocessing()({"image": str(args.image)})["image"]
    center = (
        args.center
        if args.center is not None
        else [size // 2 for size in image.shape[1:]]
    )
    model = load_model(device)
    scores = similarities(
        model, centered_crop(image, center), encode_prompts(model, args.prompt)
    )
    result = [
        {"prompt": prompt, "cosine_similarity": score}
        for prompt, score in zip(args.prompt, scores)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
