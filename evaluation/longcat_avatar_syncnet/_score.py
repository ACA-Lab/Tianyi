"""Score the audio muxed into each LongCat Avatar clip with FP32 SyncNet."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from SyncNetInstance import SyncNetInstance

from evaluation.hdtf_syncnet._score import WEIGHTS

PIPELINE = Path("/opt/tianyi/longcat-avatar/syncnet/run_pipeline.py")


def score_video(video, work, model):
    subprocess.run(
        [
            sys.executable,
            PIPELINE,
            "--videofile",
            video,
            "--reference",
            "avatar",
            "--data_dir",
            work,
            "--min_track",
            "20",
            "--facedet_scale",
            "0.5",
            "--min_face_size",
            "40",
            "--frame_rate",
            "25",
        ],
        cwd=work,
        check=True,
    )
    tracks = sorted((work / "pycrop/avatar").glob("0*.avi"))
    if len(tracks) != 1:
        raise ValueError(
            f"Expected one face track in {video.name}, found {len(tracks)}"
        )
    options = SimpleNamespace(
        tmp_dir=str(work / "pytmp"), reference="avatar", batch_size=20, vshift=15
    )
    with torch.inference_mode():
        _, confidence, distances = model.evaluate(options, videofile=str(tracks[0]))
    return {
        "video": video.name,
        "LSE-D": float(torch.from_numpy(distances).mean(dim=0).min()),
        "LSE-C": float(confidence),
    }


def main():
    output = Path("/outputs")
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    torch.mlu.set_device(0)
    torch.set_num_threads(4)
    model = SyncNetInstance(device="mlu:0")
    model.loadParameters(hf_hub_download(**WEIGHTS, filename="syncnet_v2.model"))
    detector = hf_hub_download(**WEIGHTS, filename="sfd_face.pth")
    rows = []
    for request in requests:
        with TemporaryDirectory(prefix="longcat-syncnet-") as directory:
            work = Path(directory)
            weights = work / "detectors/s3fd/weights"
            weights.mkdir(parents=True)
            (weights / "sfd_face.pth").symlink_to(detector)
            rows.append(score_video(Path(request["output"]), work, model))
    metrics = {
        "samples": len(rows),
        "LSE-D": mean(r["LSE-D"] for r in rows),
        "LSE-C": mean(r["LSE-C"] for r in rows),
    }
    (output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
