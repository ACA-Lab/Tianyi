"""Prepare and score the fixed X-Dance reference, pose, and output triples."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

from evaluation.vbench_i2v._score import DIMENSIONS, decode_all_frames, summarize

SCORE_DIMENSIONS = tuple(name for name in DIMENSIONS if name != "camera_motion")
OUTPUT = Path("/outputs")
REQUESTS = OUTPUT / "requests.jsonl"
METRIC = "vbench_i2v_xdance_proxy_macro_mean_9"


def prepare():
    from huggingface_hub import hf_hub_download

    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    dataset = {
        "repo_id": fixture["dataset_repo"],
        "revision": fixture["dataset_revision"],
        "repo_type": "dataset",
    }
    requests = []
    for position, sample in enumerate(fixture["samples"]):
        image = Path(hf_hub_download(**dataset, filename=sample["reference_image"]))
        pose = Path(hf_hub_download(**dataset, filename=sample["driver_pose_video"]))
        prompt_path = str(Path(sample["driver_pose_video"]).with_name("prompt.txt"))
        prompt = (
            Path(hf_hub_download(**dataset, filename=prompt_path)).read_text().strip()
        )
        for data, digest in (
            (image.read_bytes(), sample["reference_sha256"]),
            (pose.read_bytes(), sample["driver_pose_sha256"]),
            (prompt.encode(), sample["prompt_sha256"]),
        ):
            if sha256(data).hexdigest() != digest:
                raise ValueError(
                    f"X-Dance inputs differ from archived sample {position}"
                )
        requests.append(
            {
                "image": str(image),
                "pose": str(pose),
                "prompt": prompt,
                "frames": sample["frames"],
                "seed": 42 + position,
                "output": str(OUTPUT / "videos" / f"xdance_{position:02d}.mp4"),
            }
        )
    REQUESTS.write_text("".join(json.dumps(row) + "\n" for row in requests))


def score(device="cuda"):
    import torch
    from PIL import Image
    from vbench2_beta_i2v import VBenchI2V

    from evaluation.vbench_i2v._judge_assets import prepare_judges

    work = OUTPUT / "vbench"
    crop = work / "vbench2_beta_i2v/data/crop/1-1"
    crop.mkdir(parents=True, exist_ok=True)
    annotations = []
    for position, line in enumerate(REQUESTS.read_text().splitlines()):
        row = json.loads(line)
        video = Path(row["output"])
        if decode_all_frames(video) != row["frames"]:
            raise ValueError(f"Unexpected frame count in {video}")
        name = f"xdance-pos{position:02d}.png"
        with Image.open(row["image"]) as image:
            image.convert("RGB").save(crop / name)
        annotations.append(
            {
                "prompt_en": row["prompt"],
                "dimension": SCORE_DIMENSIONS,
                "image_name": name,
                "video_list": [str(video)],
            }
        )
    info = work / "full_info.json"
    info.write_text(json.dumps(annotations, indent=2) + "\n")
    os.chdir(work)
    torch.set_num_threads(8)

    class XDanceVBench(VBenchI2V):
        def build_full_info_json(self, *args, **kwargs):
            return str(info)

    with prepare_judges(work):
        XDanceVBench(device, str(info), str(work)).evaluate(
            str(OUTPUT / "videos"),
            name=METRIC,
            dimension_list=list(SCORE_DIMENSIONS),
            local=True,
            resolution="1-1",
        )
    raw = json.loads((work / f"{METRIC}_eval_results.json").read_text())
    result = summarize(raw, annotations, METRIC, SCORE_DIMENSIONS)
    (OUTPUT / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    {"prepare": prepare, "score": score}[parser.parse_args().stage]()
