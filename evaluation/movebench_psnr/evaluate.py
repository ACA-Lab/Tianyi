"""Reproduce the paired-frame MoveBench PSNR score on the 15 archived cases."""

import argparse
import json
import shutil
import statistics
import tarfile
from pathlib import Path

import cv2
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms.functional import to_tensor

from tianyi.models.wan_move_14b.infer import FRAMES, generate, load_model

REPO = "Ruihang/MoveBench"
REVISION = "d02e0c4d74abcc1af9f4913815b76348511f74b3"


def source_files(stem):
    return (
        f"en/video/{stem}.mp4",
        f"en/first_frame/{stem}.jpg",
        f"en/track/single/{stem}_tracks.npy",
        f"en/track/single/{stem}_visibility.npy",
    )


def prepare_inputs(directory, files):
    members = {
        name for group in files for name in group if not (directory / name).is_file()
    }
    if not members:
        return
    archive = hf_hub_download(REPO, "en.tar.gz", revision=REVISION, repo_type="dataset")
    with tarfile.open(archive, "r|gz") as bundle:
        for entry in bundle:
            name = entry.name.removeprefix("./")
            if name not in members:
                continue
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            with bundle.extractfile(entry) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            temporary.replace(path)
            members.remove(name)
            if not members:
                return
    raise FileNotFoundError(f"Missing MoveBench inputs: {sorted(members)}")


def frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            available, bgr = capture.read()
            if not available:
                return
            yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def psnr(reference, generated):
    values = []
    for expected, actual in zip(frames(reference), frames(generated), strict=True):
        difference = to_tensor(expected) - to_tensor(actual.resize(expected.size))
        values.append(float(-10 * torch.log10(difference.square().mean())))
    if len(values) != FRAMES:
        raise ValueError(
            f"Expected {FRAMES} paired frames for {generated}, got {len(values)}"
        )
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    work = args.work_dir
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    files = [source_files(case["video_id"]) for case in cases]
    inputs = work / "inputs"
    prepare_inputs(inputs, files)
    results = []
    if not args.score_only:
        model = load_model()
    for case, (video, image, track, visibility) in zip(cases, files, strict=True):
        name = Path(video).name
        generated = work / "generated" / name
        if not args.score_only:
            generate(
                model,
                inputs / image,
                inputs / track,
                inputs / visibility,
                case["caption"],
                case["seed"],
                generated,
            )
        values = psnr(inputs / video, generated)
        results.append(
            {"video": name, "mean_db": statistics.mean(values), "per_frame_db": values}
        )
    metrics = {
        "macro_mean_db": statistics.mean(row["mean_db"] for row in results),
        "paired_frames": sum(len(row["per_frame_db"]) for row in results),
        "per_video": results,
    }
    (work / "psnr.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["macro_mean_db"])


if __name__ == "__main__":
    main()
