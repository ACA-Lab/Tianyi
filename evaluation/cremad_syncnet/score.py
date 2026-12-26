"""Score CREMA-D lip synchronization with the official LatentSync evaluator."""

import argparse
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from eval.syncnet import SyncNetEval
from eval.syncnet_detect import SyncNetDetector
from huggingface_hub import hf_hub_download

MODEL = {
    "repo_id": "ByteDance/LatentSync",
    "revision": "405eda8eab9f65c1a6e0c292a5dee5a08089e2ae",
}


def score_video(scorer, video, work, device):
    source = work / "source.mp4"
    source.symlink_to(video)
    detect = work / "detect"
    detector = SyncNetDetector(device=device, detect_results_dir=str(detect))
    detector(video_path=str(source), min_track=50, scale=False)

    tracks = []
    for index, crop in enumerate(sorted((detect / "crop").glob("*.mp4"))):
        offset, distance, confidence = scorer.evaluate(
            video_path=str(crop), temp_dir=str(work / f"track-{index:02d}"), vshift=15
        )
        tracks.append(
            {
                "offset_frames": int(offset),
                "lse_d": float(distance),
                "lse_c": float(confidence),
            }
        )
    if not tracks:
        raise ValueError(
            f"SyncNet found no track of at least 50 frames in {video.name}"
        )
    return {
        "clip_id": video.stem,
        "offset_frames": int(fmean(track["offset_frames"] for track in tracks)),
        "lse_c": fmean(track["lse_c"] for track in tracks),
        "lse_d": fmean(track["lse_d"] for track in tracks),
        "tracks": tracks,
    }


def summarize(samples):
    return {
        "count": len(samples),
        "macro_mean_lse_c_confidence": fmean(sample["lse_c"] for sample in samples),
        "macro_mean_lse_d_min_distance": fmean(sample["lse_d"] for sample in samples),
        "macro_mean_av_offset_frames": fmean(
            sample["offset_frames"] for sample in samples
        ),
        "macro_mean_abs_av_offset_frames": fmean(
            abs(sample["offset_frames"]) for sample in samples
        ),
    }


def main(output, device="cuda"):
    import torch

    torch.set_num_threads(4)
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(requests) != 100:
        raise ValueError(f"Expected 100 frozen clips, found {len(requests)}")
    scorer = SyncNetEval(device=device)
    scorer.loadParameters(
        hf_hub_download(**MODEL, filename="auxiliary/syncnet_v2.model")
    )
    detector = hf_hub_download(**MODEL, filename="auxiliary/sfd_face.pth")
    samples = []
    with TemporaryDirectory(prefix="cremad-syncnet-") as directory:
        work = Path(directory)
        auxiliary = work / "checkpoints/auxiliary"
        auxiliary.mkdir(parents=True)
        (auxiliary / "sfd_face.pth").symlink_to(detector)
        current = Path.cwd()
        os.chdir(work)
        try:
            with torch.inference_mode():
                for request in requests:
                    with TemporaryDirectory(dir=work) as sample_dir:
                        samples.append(
                            score_video(
                                scorer,
                                Path(request["output"]),
                                Path(sample_dir),
                                device,
                            )
                        )
        finally:
            os.chdir(current)
    summary = summarize(samples)
    (output / "metrics.json").write_text(
        json.dumps({**summary, "per_sample": samples}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    main(Path("/outputs"), parser.parse_args().device)
