"""Generate and score the four-task VideoCoF-Bench 100-video subset."""

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DATASET = {
    "repo_id": "XiangpengYang/VideoCoF-Bench",
    "repo_type": "dataset",
    "revision": "db9c5e4c36f9cc0ea6ef0a735441bbe89577e390",
}


def prepare_requests():
    manifest = Path(hf_hub_download(**DATASET, filename="videocof_edit.jsonl"))
    categories = defaultdict(list)
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        categories[row["video"].split("/", 1)[0]].append(row)
    selected = [
        row
        for _, rows in sorted(categories.items())
        for row in sorted(rows, key=lambda row: row["id"])[:25]
    ]
    videos = Path(
        snapshot_download(
            **DATASET, allow_patterns=sorted({r["video"] for r in selected})
        )
    )
    requests = []
    for index, row in enumerate(selected):
        category, sample_id = row["id"].rsplit("_", 1)
        requests.append(
            {
                "id": row["id"],
                "task_type": category,
                "sample_id": sample_id,
                "source_video_path": str(videos / row["video"]),
                "edit_instruction": row["edit_instruction"],
                "seed": 42 + index,
            }
        )
    return videos, requests


def main(
    *,
    infer_module="tianyi.models.videocof.infer",
    device="cuda:0",
    dino_repo="/opt/tianyi/direct3d-s2/dinov2",
    clip_cache=None,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/videocof"))
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    videos, requests = prepare_requests()
    manifest = root / "requests.json"
    manifest.write_text(json.dumps(requests, indent=2) + "\n")
    edited = root / "videos"
    subprocess.run(
        [
            sys.executable,
            "-m",
            infer_module,
            "--requests",
            str(manifest),
            "--output-dir",
            str(edited),
        ],
        check=True,
    )
    score(root, videos, manifest, edited, device, dino_repo, clip_cache)


def score(root, videos, manifest, edited, device, dino_repo, clip_cache=None):
    metrics = root / "metrics.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(os.environ["VIDEOCOF_SOURCE"]) / "metric/compute_clip_score.py"),
            "--input_json",
            str(manifest),
            "--video_root",
            str(videos),
            "--edited_video_root",
            str(edited),
            "--edited_video_pattern",
            "gen_{task_type}_{sample_id}.mp4",
            "--num_frames",
            "33",
            "--clip_model",
            "ViT-B/32",
            *(["--clip_download_root", clip_cache] if clip_cache else []),
            "--dino_model_name",
            "dinov2_vits14",
            "--dino_repo",
            dino_repo,
            "--device",
            device,
            "--output_json",
            str(metrics),
        ],
        check=True,
    )
    averages = json.loads(metrics.read_text())["averages"]
    if averages["num_samples"] != 100 or averages["dino_num_samples"] != 100:
        raise RuntimeError(f"Incomplete CLIP or DINO coverage in {metrics}")


if __name__ == "__main__":
    main()
