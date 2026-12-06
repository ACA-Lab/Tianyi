"""Score generated mouth motion against the overlapping conditioning audio."""

import json
import pickle
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from SyncNetInstance import SyncNetInstance

SYNCNET = Path("/opt/tianyi/syncnet")
MUX_FFMPEG = Path("/opt/tianyi/ffmpeg44/bin/ffmpeg")
FIXTURES = Path(__file__).with_name("fixtures.json")
WEIGHTS = {
    "repo_id": "lithiumice/syncnet",
    "revision": "16abbb51f33a0f34acd9add2ad0741bce6496531",
}


def mux(video, audio, duration, target, *, ffmpeg=MUX_FFMPEG, ffprobe="ffprobe"):
    probe = json.loads(
        subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                video,
            ]
        )
    )
    stream = next(row for row in probe["streams"] if row["codec_type"] == "video")
    fps = Fraction(stream["avg_frame_rate"])
    frames = int(
        min(Fraction(probe["format"]["duration"]), Fraction(str(duration))) * fps
    )
    overlap = float(frames / fps)
    filters = (
        f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS[v];"
        f"[1:a]atrim=start=0:duration={overlap:.6f},asetpts=PTS-STARTPTS[a]"
    )
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-i",
            audio,
            "-filter_complex",
            filters,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-t",
            f"{overlap:.6f}",
            "-movflags",
            "+faststart",
            target,
        ],
        check=True,
    )
    return frames, overlap


@torch.inference_mode()
def score_video(scorer, video, work, *, syncnet=SYNCNET):
    name = video.stem
    subprocess.run(
        [
            sys.executable,
            syncnet / "run_pipeline.py",
            "--videofile",
            video,
            "--reference",
            name,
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
    with (work / "pywork" / name / "faces.pckl").open("rb") as file:
        detections = pickle.load(file)
    tracks = sorted((work / "pycrop" / name).glob("*.avi"))
    options = SimpleNamespace(
        reference=name, tmp_dir=str(work / "pytmp"), vshift=15, batch_size=20
    )
    scores = []
    for track in tracks:
        _, confidence, distances = scorer.evaluate(options, str(track))
        # SyncNet returns one distance vector per frame.
        distance = torch.from_numpy(distances).T.contiguous().mean(1).min().item()
        scores.append({"distance": distance, "confidence": float(confidence)})
    return {
        "detector_frames": len(detections),
        "frames_with_face_detection": sum(bool(faces) for faces in detections),
        "tracks": scores,
        "distance": fmean(score["distance"] for score in scores) if scores else None,
        "confidence": fmean(score["confidence"] for score in scores)
        if scores
        else None,
    }


def main(
    output,
    *,
    fixtures=FIXTURES,
    muxed_audio=False,
    syncnet=SYNCNET,
    device=None,
    mux_video=mux,
    require_all_tracks=False,
):
    fixture = json.loads(fixtures.read_text())
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(requests) != len(fixture["clips"]):
        raise ValueError("The number of requests differs from the frozen clips")
    detector = hf_hub_download(**WEIGHTS, filename="sfd_face.pth")
    scorer = SyncNetInstance(device=device)
    scorer.loadParameters(hf_hub_download(**WEIGHTS, filename="syncnet_v2.model"))
    copies = output / "scoring_videos"
    if not muxed_audio:
        copies.mkdir(exist_ok=True)
    samples = []
    with TemporaryDirectory(prefix="syncnet-") as directory:
        work = Path(directory)
        weights = work / "detectors/s3fd/weights"
        weights.mkdir(parents=True)
        (weights / "sfd_face.pth").symlink_to(detector)
        for position, (request, clip) in enumerate(zip(requests, fixture["clips"])):
            video = Path(request["output"])
            sample = {"position": position, "seed": request["seed"]}
            if not muxed_audio:
                scoring_copy = copies / f"{position:02d}.mp4"
                frames, overlap = mux_video(
                    video, request["audio"], clip["duration_seconds"], scoring_copy
                )
                sample.update(scoring_frames=frames, overlap_seconds=overlap)
                video = scoring_copy
            scored = score_video(scorer, video, work, syncnet=syncnet)
            if require_all_tracks and len(scored["tracks"]) != 1:
                raise ValueError(f"Expected one face track for {video.name}")
            samples.append({**sample, **scored})
    valid = [sample for sample in samples if sample["distance"] is not None]
    metrics = {
        "valid_samples": len(valid),
        "distance_mean": fmean(sample["distance"] for sample in valid)
        if valid
        else None,
        "confidence_mean": fmean(sample["confidence"] for sample in valid)
        if valid
        else None,
        "samples": samples,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        json.dumps({key: value for key, value in metrics.items() if key != "samples"})
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--muxed-audio", action="store_true")
    args = parser.parse_args()
    main(Path("/outputs"), fixtures=args.fixtures, muxed_audio=args.muxed_audio)
