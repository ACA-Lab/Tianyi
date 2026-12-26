"""Evaluate Live-Avatar on seven StreamEval avatar-performance clips."""

import argparse
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from urllib.request import urlretrieve

DATASET = "https://huggingface.co/datasets/StreamEval/StreamEval/resolve/9cde56a10e3a5b081bff07b5d634564c8c974cd3"
SYNCNET = {
    "repo_id": "ByteDance/LatentSync",
    "revision": "405eda8eab9f65c1a6e0c292a5dee5a08089e2ae",
}
CASES = Path(__file__).with_name("cases.json")
OUTPUT = Path("/outputs/live_avatar")


def prepare(host_output):
    requests = {}
    for case in json.loads(CASES.read_text()):
        request = {"prompt": case["prompt"], "num_clip": 100}
        for kind in ("image", "audio"):
            asset = case[kind]
            path = host_output / asset["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                urlretrieve(f"{DATASET}/{asset['path']}", path)
            if sha256(path.read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError(f"Unexpected StreamEval input: {path}")
            request[kind] = str(OUTPUT / asset["path"])
        requests[case["id"]] = request
    (host_output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def score(output, *, device="cuda"):
    from huggingface_hub import hf_hub_download
    from syncnet_pipeline import PipelineConfig, SyncNetPipeline

    metrics = SyncNetPipeline(
        PipelineConfig(
            min_track=10,
            syncnet_weights=hf_hub_download(
                **SYNCNET, filename="auxiliary/syncnet_v2.model"
            ),
            s3fd_weights=hf_hub_download(**SYNCNET, filename="auxiliary/sfd_face.pth"),
        ),
        device=device,
    )
    samples = []
    for case in json.loads(CASES.read_text()):
        video = output / f"{case['id']}.mp4"
        audio = output / case["audio"]["path"]
        offsets, _, _, confidence, distance, _, _ = metrics.inference(
            video_path=str(video), audio_path=str(audio)
        )
        samples.append(
            {
                "id": case["id"],
                "offset_frames": [int(offset) for offset in offsets],
                "confidence": float(confidence) if offsets else None,
                "distance": float(distance) if offsets else None,
            }
        )
    scorable = [sample for sample in samples if sample["confidence"] is not None]
    summary = {
        "sample_count": len(samples),
        "scored_count": len(scorable),
        "mean_confidence": fmean(sample["confidence"] for sample in scorable)
        if scorable
        else None,
        "mean_distance": fmean(sample["distance"] for sample in scorable)
        if scorable
        else None,
        "samples": samples,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.score_only:
        score(OUTPUT)
        return

    root = Path(__file__).resolve().parents[2]
    host_output = (
        Path(os.environ.get("TIANYI_OUTPUT_DIR", root / "outputs")) / OUTPUT.name
    )
    host_output.mkdir(parents=True, exist_ok=True)
    prepare(host_output)
    subprocess.run(
        [
            "bash",
            str(root / "tianyi/models/live_avatar/run.sh"),
            "--requests",
            str(OUTPUT / "requests.json"),
            "--output-dir",
            str(OUTPUT),
        ],
        check=True,
    )
    env = {**os.environ, "GPU_ID": os.environ.get("GPU_ID", "0").split(",")[0]}
    subprocess.run(
        [
            "bash",
            str(root / "scripts/run_a100.sh"),
            "a100-cu124-mochabench-syncnet",
            "python",
            "-m",
            "evaluation.live_avatar_syncnet.evaluate",
            "--score-only",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
