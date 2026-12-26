"""Prepare the frozen VCTK utterances or score rendered videos with MoChaBench."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = {
    "dataset": "jspaulsen/vctk",
    "revision": "fb74847570d78d2b23e83193d8e55df80e6271b2",
    "config": "default",
    "split": "train",
}
SYNCNET = {
    "repo_id": "ByteDance/LatentSync",
    "revision": "405eda8eab9f65c1a6e0c292a5dee5a08089e2ae",
}
PROMPT = (
    "A cinematic medium close-up of an adult character speaking naturally to camera in a quiet, softly lit interior. "
    "The character has a distinct but natural expression and gestures subtly while delivering the supplied speech. "
)


def audio_path(work_dir, sample):
    return work_dir / "audio" / f"{sample['id']}.wav"


def video_path(work_dir, sample):
    return work_dir / "videos" / f"{sample['id']}.mp4"


def prepare(work_dir, cases, initial_noise_dir=None):
    (work_dir / "audio").mkdir(parents=True, exist_ok=True)
    with (work_dir / "requests.jsonl").open("w") as requests:
        for sample in cases:
            audio = audio_path(work_dir, sample)
            if not audio.exists():
                query = urlencode(
                    {**DATASET, "offset": sample["row_index"], "length": 1}
                )
                with urlopen(
                    f"https://datasets-server.huggingface.co/rows?{query}", timeout=60
                ) as response:
                    row = json.load(response)["rows"][0]["row"]
                if (
                    row["id"] != sample["row"]
                    or row["text"].strip() != sample["transcript"]
                ):
                    raise ValueError(f"Unexpected VCTK row at {sample['row_index']}")
                with urlopen(row["audio"][0]["src"], timeout=60) as response:
                    data = response.read()
                if sha256(data).hexdigest() != sample["sha256"]:
                    raise ValueError(f"Unexpected audio content for {sample['row']}")
                audio.write_bytes(data)
            request = {
                "audio": str(audio),
                "output": str(video_path(work_dir, sample)),
                "prompt": PROMPT + sample["transcript"],
                "seed": sample["seed"],
            }
            if initial_noise_dir is not None:
                from evaluation.mocha_vctk_syncnet._a100_noise import verified_noise

                request["initial_noise"] = str(
                    verified_noise(initial_noise_dir, sample)
                )
            requests.write(json.dumps(request) + "\n")


def score(work_dir, cases):
    from huggingface_hub import hf_hub_download
    from syncnet_pipeline import PipelineConfig, SyncNetPipeline

    scorer = SyncNetPipeline(
        PipelineConfig(
            s3fd_weights=hf_hub_download(**SYNCNET, filename="auxiliary/sfd_face.pth"),
            syncnet_weights=hf_hub_download(
                **SYNCNET, filename="auxiliary/syncnet_v2.model"
            ),
            min_track=10,
            frame_rate=25,
            facedet_scale=0.25,
            crop_scale=0.40,
            num_failed_det=25,
            min_face_size=100,
            batch_size=20,
            vshift=15,
        ),
        device="cpu",
    )
    samples = []
    for case in cases:
        offsets, confidences, distances, best, nearest, _, _ = scorer.inference(
            video_path=str(video_path(work_dir, case)),
            audio_path=str(audio_path(work_dir, case)),
        )
        samples.append(
            {
                "id": case["id"],
                "offset_frames": [int(x) for x in offsets],
                "track_confidences": [float(x) for x in confidences],
                "track_distances": [float(x) for x in distances],
                "confidence": float(best) if offsets else None,
                "distance": float(nearest) if offsets else None,
            }
        )
    scorable = [sample for sample in samples if sample["confidence"] is not None]
    result = {
        "min_track": 10,
        "samples_total": len(samples),
        "samples_scored": len(scorable),
        "mean_syncnet_confidence": fmean(x["confidence"] for x in scorable)
        if scorable
        else None,
        "mean_syncnet_distance": fmean(x["distance"] for x in scorable)
        if scorable
        else None,
        "samples": samples,
    }
    (work_dir / "syncnet_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--initial-noise-dir", type=Path)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    if args.prepare:
        prepare(args.work_dir.resolve(), cases, args.initial_noise_dir)
    else:
        score(args.work_dir, cases)


if __name__ == "__main__":
    main()
