"""Measure SyncNet distance and confidence on the generated HDTF video."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download
from SyncNetInstance import SyncNetInstance

WEIGHTS = {
    "repo_id": "lithiumice/syncnet",
    "revision": "16abbb51f33a0f34acd9add2ad0741bce6496531",
}


def score(video, work):
    weights = work / "detectors/s3fd/weights"
    weights.mkdir(parents=True)
    (weights / "sfd_face.pth").symlink_to(
        hf_hub_download(**WEIGHTS, filename="sfd_face.pth")
    )
    subprocess.run(
        [
            sys.executable,
            "/opt/tianyi/syncnet/run_pipeline.py",
            "--videofile",
            video,
            "--reference",
            "hdtf",
            "--data_dir",
            work,
            "--min_track",
            "20",
            "--facedet_scale",
            "0.5",
            "--min_face_size",
            "40",
        ],
        cwd=work,
        check=True,
    )
    tracks = sorted((work / "pycrop/hdtf").glob("0*.avi"))
    if len(tracks) != 1:
        raise ValueError(
            f"Expected one face track in the HDTF clip, found {len(tracks)}"
        )
    scorer = SyncNetInstance()
    scorer.loadParameters(hf_hub_download(**WEIGHTS, filename="syncnet_v2.model"))
    options = argparse.Namespace(
        tmp_dir=str(work / "score"), reference="hdtf", batch_size=20, vshift=15
    )
    with torch.inference_mode():
        offset, confidence, distances = scorer.evaluate(
            options, videofile=str(tracks[0])
        )
    return {
        "sync_d": torch.from_numpy(distances.T.copy()).mean(dim=1).min().item(),
        "sync_c": float(confidence),
        "offset_frames": int(offset),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    video = args.video.resolve()
    with TemporaryDirectory(prefix="multitalk-syncnet-") as directory:
        result = score(video, Path(directory))
    video.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
