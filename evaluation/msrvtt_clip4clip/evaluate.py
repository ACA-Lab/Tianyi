"""Evaluate text/video retrieval on the frozen MSR-VTT 15-pair subset."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare_video(sample, directory):
    from torch.hub import download_url_to_file

    output = directory / f"{sample['video_id']}.mp4"
    if (
        output.is_file()
        and hashlib.sha256(output.read_bytes()).hexdigest() == sample["clip_sha256"]
    ):
        return output

    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        source = Path(scratch) / "source.mp4"
        clip = Path(scratch) / "clip.mp4"
        download_url_to_file(
            sample["url"], str(source), hash_prefix=sample["source_sha256"]
        )
        duration = sample["end_seconds"] - sample["start_seconds"]
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-ss",
                str(sample["start_seconds"]),
                "-i",
                source,
                "-t",
                str(duration),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                str(sample["encoder_threads"]),
                clip,
            ],
            check=True,
        )
        if hashlib.sha256(clip.read_bytes()).hexdigest() != sample["clip_sha256"]:
            raise ValueError(f"{sample['video_id']} differs from the frozen clip")
        clip.replace(output)
    return output


def score(matrix, ids):
    if matrix.shape != (len(ids), len(ids)) or not np.isfinite(matrix).all():
        raise ValueError("Expected one finite similarity for every caption/video pair")
    targets = np.arange(len(ids))[:, None]
    text_ranks = (np.argsort(-matrix, axis=1) == targets).argmax(axis=1) + 1
    video_ranks = (np.argsort(-matrix.T, axis=1) == targets).argmax(axis=1) + 1
    return {
        "metric": "msrvtt_test1k_15subset_text_to_video_recall_at_1",
        "value": float(np.mean(text_ranks == 1)),
        "text_to_video_recall_at_5": float(np.mean(text_ranks <= 5)),
        "video_to_text_recall_at_1": float(np.mean(video_ranks == 1)),
        "text_to_video_ranks": text_ranks.tolist(),
        "video_to_text_ranks": video_ranks.tolist(),
        "ids": ids,
    }


def main(load=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/clip4clip"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare-only", action="store_true")
    action.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    samples = json.loads(FIXTURES.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = args.output_dir / "similarity_matrix.npy"
    if not args.score_only:
        videos = [
            prepare_video(sample, args.output_dir / "videos") for sample in samples
        ]
        if args.prepare_only:
            return
        from tianyi.models.clip4clip.infer import load_model, similarities

        model, tokenizer = (load or load_model)()
        captions = [sample["caption"] for sample in samples]
        np.save(matrix_path, similarities(model, tokenizer, videos, captions))
    result = score(np.load(matrix_path), [sample["video_id"] for sample in samples])
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["value"])


if __name__ == "__main__":
    main()
