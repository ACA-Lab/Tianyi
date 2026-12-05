"""Evaluate MTVCraft on the archived single-speaker author example."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT = "A man speaks in a warmly lit room while facing the camera."
SPEECH_SHA256 = "701668dcd21e98faceb78d40746e5c19675cdafddf8d56f1ac67f2383569b576"


def prepare(output):
    from huggingface_hub import hf_hub_download

    from tianyi.models.mtvcraft.infer import MODEL, REVISION, write_silence

    video = hf_hub_download(MODEL, "video.mp4", revision=REVISION)
    speech = output / "speech.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "6",
            "-i",
            video,
            "-t",
            "2.1",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(speech),
        ],
        check=True,
    )
    if hashlib.sha256(speech.read_bytes()).hexdigest() != SPEECH_SHA256:
        raise ValueError("The extracted author audio differs from the archived WAV")
    write_silence(output / "silence.wav", frames=33600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/mtvcraft/vbench")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(output)
        return
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_a100.sh"
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "a100-cu124-mtvcraft-audio",
                "python",
                "-m",
                "evaluation.mtvcraft_vbench.evaluate",
                "--prepare-only",
                "--output-dir",
                "/outputs",
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/mtvcraft/run.sh",
                "--speech",
                "/outputs/speech.wav",
                "--silence",
                "/outputs/silence.wav",
                "--prompt",
                PROMPT,
                "--seed",
                "188",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            runner,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "51",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
