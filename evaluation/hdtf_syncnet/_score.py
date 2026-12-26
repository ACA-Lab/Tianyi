"""Score SyncNet distance on the audio track muxed into the generated video."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from SyncNetInstance import SyncNetInstance

SYNCNET = Path("/opt/tianyi/hdtf-syncnet")
WEIGHTS = {
    "repo_id": "lithiumice/syncnet",
    "revision": "16abbb51f33a0f34acd9add2ad0741bce6496531",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()

    os.environ["PATH"] = "/opt/tianyi/multitalk/bin:" + os.environ["PATH"]
    torch.set_num_threads(4)
    model = SyncNetInstance(device="cpu")
    model.loadParameters(hf_hub_download(**WEIGHTS, filename="syncnet_v2.model"))
    detector = hf_hub_download(**WEIGHTS, filename="sfd_face.pth")
    with TemporaryDirectory(prefix="hdtf-syncnet-") as directory:
        work = Path(directory)
        weights = work / "detectors/s3fd/weights"
        weights.mkdir(parents=True)
        (weights / "sfd_face.pth").symlink_to(detector)
        subprocess.run(
            [
                sys.executable,
                SYNCNET / "run_pipeline.py",
                "--videofile",
                args.video.resolve(),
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
        if not tracks:
            raise ValueError("No eligible SyncNet face tracks")
        options = SimpleNamespace(
            tmp_dir=str(work / "pytmp"), reference="hdtf", batch_size=20, vshift=15
        )
        offset, confidence, distances = model.evaluate(
            options, videofile=str(tracks[-1])
        )
        metrics = {
            "syncnet_distance": float(torch.from_numpy(distances).mean(dim=0).min()),
            "syncnet_confidence": float(confidence),
            "offset_frames": int(offset),
            "face_tracks": len(tracks),
        }
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
