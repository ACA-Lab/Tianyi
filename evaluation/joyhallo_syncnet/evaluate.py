"""Score JoyHallo's complete author example against its Mandarin driving audio."""

import argparse
import json
import os
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from urllib.request import urlretrieve

SOURCE = "https://raw.githubusercontent.com/jdh-algo/JoyHallo/dbbe5b2db754ff1e707bdde3fc41a23b585aea17"
FIXTURE = {
    "reference_images/1.jpg": "362a14590bbfa4517e00338941f87f51fa9d6da0beaa827f6ba28a0e490888d4",
    "driving_audios/0.wav": "9c3cf9558d149de8363c1dc3bdb1bf87f7242ef934b92ff110dc94465d81bddd",
}
SYNCNET = {
    "repo_id": "ByteDance/LatentSync",
    "revision": "405eda8eab9f65c1a6e0c292a5dee5a08089e2ae",
}


def prepare(output):
    for name, digest in FIXTURE.items():
        path = output / Path(name).name
        if not path.exists():
            urlretrieve(f"{SOURCE}/examples/{name}", path)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected author example: {path}")


def score(output):
    import torch
    from eval.syncnet import SyncNetEval
    from eval.syncnet_detect import SyncNetDetector
    from huggingface_hub import hf_hub_download

    torch.set_num_threads(8)
    video = output / "generated.mp4"
    audio = output / "0.wav"
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,avg_frame_rate",
            "-of",
            "json",
            str(video),
        ]
    )
    stream = json.loads(probe)["streams"][0]
    if (stream["nb_read_frames"], stream["avg_frame_rate"]) != ("422", "25/1"):
        raise ValueError(f"Expected 422 frames at 25 fps, found {stream}")

    scorer = SyncNetEval(device="cpu")
    scorer.loadParameters(
        hf_hub_download(**SYNCNET, filename="auxiliary/syncnet_v2.model")
    )
    detector_weights = hf_hub_download(**SYNCNET, filename="auxiliary/sfd_face.pth")
    with tempfile.TemporaryDirectory(prefix="joyhallo-syncnet-") as directory:
        work = Path(directory)
        auxiliary = work / "checkpoints/auxiliary"
        auxiliary.mkdir(parents=True)
        (auxiliary / "sfd_face.pth").symlink_to(detector_weights)
        mux = work / "generated_same_audio.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "8",
                "-i",
                str(video),
                "-i",
                str(audio),
                "-filter_complex",
                "[0:v]trim=end_frame=422,setpts=PTS-STARTPTS[v]",
                "-map",
                "[v]",
                "-map",
                "1:a:0",
                "-c:v",
                "ffv1",
                "-threads",
                "8",
                "-c:a",
                "pcm_s16le",
                str(mux),
            ],
            check=True,
        )
        detect = work / "detect"
        previous = Path.cwd()
        os.chdir(work)
        try:
            detector = SyncNetDetector(device="cpu", detect_results_dir=str(detect))
            detector(video_path=str(mux), min_track=50)
            tracks = [
                scorer.evaluate(
                    video_path=str(crop), temp_dir=str(work / "track"), vshift=15
                )
                for crop in sorted((detect / "crop").glob("*.mp4"))
            ]
        finally:
            os.chdir(previous)

    if not tracks:
        raise ValueError("SyncNet found no face track of at least 50 frames")
    metrics = {
        "sample_count": 1,
        "frames": 422,
        "fps": 25,
        "offset_frames": int(fmean(offset for offset, _, _ in tracks)),
        "minimum_distance": fmean(distance for _, distance, _ in tracks),
        "syncnet_confidence_single_author_sample": fmean(
            confidence for _, _, confidence in tracks
        ),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-only", type=Path, help="Directory with generated.mp4 and 0.wav"
    )
    args = parser.parse_args()
    if args.score_only is not None:
        score(args.score_only.resolve())
        return

    root = Path(__file__).resolve().parents[2]
    host_output = (
        Path(os.environ.get("TIANYI_OUTPUT_DIR", root / "outputs")) / "joyhallo_v1"
    )
    host_output.mkdir(parents=True, exist_ok=True)
    prepare(host_output)
    output = Path("/outputs/joyhallo_v1")
    subprocess.run(
        [
            "bash",
            str(root / "tianyi/models/joyhallo_v1/run.sh"),
            "--image",
            str(output / "1.jpg"),
            "--audio",
            str(output / "0.wav"),
            "--output",
            str(output / "generated.mp4"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "bash",
            str(root / "scripts/run_a100.sh"),
            "a100-cu124-latentsync-cpu",
            "python",
            "-m",
            "evaluation.joyhallo_syncnet.evaluate",
            "--score-only",
            str(output),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
