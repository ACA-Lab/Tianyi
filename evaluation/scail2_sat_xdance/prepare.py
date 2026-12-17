"""Prepare the archived X-Dance cases from the publisher's dataset."""

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu.utils.gpu_migration  # noqa: F401
from huggingface_hub import snapshot_download
from PIL import Image
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from torch.hub import download_url_to_file, get_dir

from evaluation.scail2_sat_xdance._masks import driving_mask, reference_mask

SAM2_WEIGHT = (
    "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
)
FIXTURES = Path(__file__).with_name("fixtures.json")


def sam_models():
    weights = Path(get_dir()) / "checkpoints/sam2_hiera_large.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.is_file():
        download_url_to_file(SAM2_WEIGHT, str(weights))
    config = "sam2_hiera_l.yaml"
    return (
        SAM2ImagePredictor(build_sam2(config, str(weights), device="mlu:0")),
        build_sam2_video_predictor(config, str(weights), device="mlu:0"),
    )


def ffmpeg(source, output, *options):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            *options,
            str(output),
        ],
        check=True,
    )


def prepare_driver(predictor, driving, pose, cache):
    directory = cache / f"{driving.parent.parent.name}-{driving.parent.name}"
    directory.mkdir()
    mask = directory / "mask.mp4"
    crop = directory / "pose.mp4"
    frames = driving_mask(predictor, driving, pose, directory / "frames", mask)
    ffmpeg(
        pose,
        crop,
        "-frames:v",
        str(frames),
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "0",
        "-preset",
        "ultrafast",
    )
    if frames < 33:
        raise ValueError(f"{driving} has {frames} frames, expected at least 33")
    indexes = [math.floor(i * (frames - 1) / 32 + 0.5) for i in range(33)]
    selector = "+".join(f"eq(n,{i})" for i in indexes)
    paths = []
    for source, name in ((crop, "rendered_v2.mp4"), (mask, "rendered_mask_v2.mp4")):
        output = directory / name
        ffmpeg(
            source,
            output,
            "-vf",
            f"select='{selector}',settb=AVTB,setpts=N/(6.6*TB)",
            "-vsync",
            "0",
            "-an",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "rgb24",
            "-video_track_timescale",
            "10000",
        )
        paths.append(output)
    return paths


def prepare(dataset, spec, outputs, cache):
    image_predictor, video_predictor = sam_models()
    (outputs / "inputs").mkdir(exist_ok=True)
    drivers = {}
    requests = []
    annotations = []
    for case in spec["fixtures"]:
        assets = {role: dataset / path for role, path in case["assets"].items()}
        prompt = " ".join(assets["prompt_file"].read_text().split())
        if prompt != case["prompt"]:
            raise ValueError(f"Prompt differs for {case['fixture_id']}")
        fixture_id = case["fixture_id"]
        condition = outputs / "conditions" / fixture_id
        condition.mkdir(parents=True, exist_ok=True)
        reference = assets["reference_image"]
        shutil.copyfile(reference, condition / "ref.png")
        with Image.open(reference) as image:
            rgb = image.convert("RGB")
            rgb.save(outputs / "inputs" / case["image_name"])
        image_predictor.set_image(rgb)
        Image.fromarray(reference_mask(image_predictor, reference)).save(
            condition / "ref_mask.png"
        )
        driving = assets["driving_video"]
        if driving not in drivers:
            drivers[driving] = prepare_driver(
                video_predictor, driving, assets["pose_video"], cache
            )
        for path in drivers[driving]:
            shutil.copyfile(path, condition / path.name)
        requests.append(
            {
                "condition": str(condition),
                "prompt": prompt,
                "seed": case["seed"],
                "output": str(outputs / "videos" / f"{fixture_id}.mp4"),
            }
        )
        annotations.append(
            {
                "prompt_en": prompt,
                "dimension": spec["dimensions"],
                "image_name": case["image_name"],
                "auxiliary_info": {},
            }
        )
    (outputs / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests)
    )
    (outputs / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False)
    )


@torch.inference_mode()
def main():
    torch.mlu.set_device(0)
    spec = json.loads(FIXTURES.read_text())
    dataset = Path(
        snapshot_download(**spec["dataset"], allow_patterns=list(spec["files"]))
    )
    for filename, expected in spec["files"].items():
        digest = hashlib.sha256()
        with (dataset / filename).open("rb") as asset:
            for block in iter(lambda: asset.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"X-Dance asset differs from the evaluated revision: {filename}"
            )
    with TemporaryDirectory(prefix="scail2-xdance-") as cache:
        prepare(dataset, spec, Path("/outputs"), Path(cache))


if __name__ == "__main__":
    main()
