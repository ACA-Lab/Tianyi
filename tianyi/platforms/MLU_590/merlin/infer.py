"""Score vertebral CT crops against the eight Merlin evaluation prompts."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from merlin.models.build import MerlinArchitecture
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
)

from tianyi.platforms.MLU_590.merlin.vertebrae import VERTEBRAE
from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
ROI = (224, 224, 160)
PROMPTS = (
    "ct demonstrates vertebral compression fracture",
    "a fracture of the vertebral body is present",
    "there is a thoracolumbar spine fracture",
    "vertebral fractures are seen",
    "ct demonstrates no vertebral compression fracture",
    "the vertebral bodies are intact without fracture",
    "no fracture of the thoracolumbar spine is present",
    "there are no vertebral fractures",
)


def load_model():
    checkpoint = hf_hub_download(
        "stanfordmimi/Merlin",
        "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt",
        revision="8789c761787c7686e45c7bc95036adb804c1cfa0",
    )
    with open(checkpoint, "rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != "e274ec09ba6cf86ab4e5b9923a346e1ef35b4150607896264941875975674ff6":
        raise ValueError("Unexpected Merlin checkpoint SHA-256")
    text_config = snapshot_download(
        "yikuan8/Clinical-Longformer",
        revision="5e2ebe8f6e98d4751eaf71a8514e0edbe73989a2",
        allow_patterns=["*.json", "merges.txt"],
    )
    model = MerlinArchitecture(text_config=text_config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(DEVICE)


def preprocessing():
    keys = ("image", "mask")
    return Compose(
        [
            LoadImaged(keys=keys),
            EnsureChannelFirstd(keys=keys),
            Orientationd(keys=keys, axcodes="RAS"),
            Spacingd(keys=keys, pixdim=(1.5, 1.5, 3.0), mode=("bilinear", "nearest")),
            ScaleIntensityRanged(
                keys="image", a_min=-1000, a_max=1000, b_min=0, b_max=1, clip=True
            ),
        ]
    )


def crop_at(image, center):
    deficits = [max(0, size - axis) for axis, size in zip(image.shape, ROI)]
    padding = [
        width
        for deficit in reversed(deficits)
        for width in (deficit // 2, deficit - deficit // 2)
    ]
    if any(padding):
        image = torch.nn.functional.pad(image, padding)
    starts = [
        max(0, min(position + deficit // 2 - size // 2, axis - size))
        for position, deficit, axis, size in zip(center, deficits, image.shape, ROI)
    ]
    bounds = tuple(slice(start, start + size) for start, size in zip(starts, ROI))
    return image[bounds].contiguous()[None, None]


@torch.inference_mode()
def infer(cases):
    torch.set_num_threads(8)
    set_precision()
    model = load_model()
    transform = preprocessing()
    text = model.encode_text(PROMPTS)
    text = text / text.norm(dim=-1, keepdim=True)
    for case in cases:
        data = transform({"image": case["image"], "mask": case["mask"]})
        image, mask = data["image"][0], data["mask"][0].long()
        for name in case.get("vertebrae", VERTEBRAE):
            voxels = torch.nonzero(mask == VERTEBRAE[name], as_tuple=False)
            if not voxels.numel():
                continue
            center = voxels.float().mean(0).round().long().tolist()
            crop = crop_at(image, center).to(DEVICE).float()
            features, _ = model.encode_image(crop)
            features = features / features.norm(dim=-1, keepdim=True)
            scores = (features @ text.T)[0].cpu().tolist()
            yield {
                "subject_id": case["subject_id"],
                "vertebra": name,
                "similarities": scores,
                "prediction": int(sum(scores[:4]) / 4 > sum(scores[4:]) / 4),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.image:
        if args.mask is None:
            parser.error("--image requires --mask")
        cases = [
            {
                "subject_id": args.image.name.removesuffix(".nii.gz").removesuffix(
                    ".nii"
                ),
                "image": str(args.image),
                "mask": str(args.mask),
            }
        ]
    else:
        cases = json.loads(args.manifest.read_text())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = list(infer(cases))
    args.output.write_text(json.dumps(predictions, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
