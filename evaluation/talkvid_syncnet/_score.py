"""Score the longest generated face track per TalkVid clip with CPU SyncNet."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from huggingface_hub import hf_hub_download
from SyncNetInstance import SyncNetInstance

SYNCNET = Path("/opt/tianyi/syncnet")
WEIGHTS = {
    "repo_id": "lithiumice/syncnet",
    "revision": "16abbb51f33a0f34acd9add2ad0741bce6496531",
}


def frame_count(track):
    return int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nw=1:nk=1",
                track,
            ]
        )
    )


def score(scorer, video, name, work, source=SYNCNET):
    subprocess.run(
        [
            sys.executable,
            source / "run_pipeline.py",
            "--videofile",
            video,
            "--reference",
            name,
            "--data_dir",
            work,
            "--min_track",
            "25",
            "--min_face_size",
            "30",
            "--facedet_scale",
            "0.5",
        ],
        cwd=work,
        check=True,
    )
    tracks = (work / "pycrop" / name).glob("0*.avi")
    lengths = {track: frame_count(track) for track in tracks}
    if not lengths:
        raise RuntimeError(f"No eligible SyncNet face track in {video}")
    chosen = max(lengths, key=lambda track: (lengths[track], track.name))
    options = SimpleNamespace(
        tmp_dir=str(work / "pytmp"), reference=name, batch_size=20, vshift=15
    )
    offset, confidence, distances = scorer.evaluate(options, videofile=str(chosen))
    return {
        "offset_frames": int(offset),
        "confidence": float(confidence),
        "minimum_embedding_distance": float(np.mean(distances, axis=0).min()),
        "track_count": len(lengths),
        "selected_track_frames": lengths[chosen],
    }


def main(output, source=SYNCNET):
    requests = [
        json.loads(row) for row in (output / "requests.jsonl").read_text().splitlines()
    ]
    scorer = SyncNetInstance(device="cpu")
    scorer.loadParameters(hf_hub_download(**WEIGHTS, filename="syncnet_v2.model"))
    detector = hf_hub_download(**WEIGHTS, filename="sfd_face.pth")
    samples = []
    with TemporaryDirectory(prefix="talkvid-syncnet-") as directory:
        work = Path(directory)
        weights = work / "detectors/s3fd/weights"
        weights.mkdir(parents=True)
        (weights / "sfd_face.pth").symlink_to(detector)
        for position, request in enumerate(requests):
            samples.append(
                {
                    "test_row": request["test_row"],
                    "seed": request["seed"],
                    **score(scorer, request["output"], f"{position:03d}", work, source),
                }
            )
    metrics = {
        "samples_scored": len(samples),
        "confidence_mean": fmean(sample["confidence"] for sample in samples),
        "mean_minimum_embedding_distance": fmean(
            sample["minimum_embedding_distance"] for sample in samples
        ),
        "samples": samples,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SYNCNET)
    main(Path("/outputs"), parser.parse_args().source)
