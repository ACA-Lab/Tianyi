"""Generate a single-speaker MTVCraft video from a local WAV and a prompt."""

import argparse
import os
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

MODEL = "BAAI/MTVCraft"
REVISION = "ba648ae640757dcf86969af61aa95905d18c4bb7"


def speech_frames(speech):
    with wave.open(str(speech), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
            1,
            2,
            16000,
        ):
            raise ValueError("Expected a mono, PCM 16-bit WAV at 16 kHz")
        return wav.getnframes()


def write_silence(output, frames):
    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, 16000, frames, "NONE", "not compressed"))
        wav.writeframes(bytes(2 * frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument(
        "--silence", type=Path, help="Use an existing silent WAV track."
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=188)
    args = parser.parse_args()
    speech = args.speech.resolve()
    output = args.output.resolve()
    source = Path(os.environ["TIANYI_MTVCRAFT_SOURCE"])
    checkpoints = snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=[
            "mtv/single/latest",
            "mtv/single/1/mp_rank_00_model_states.pt",
            "t5-v1_1-xxl/*",
            "vae/3d-vae.pt",
            "wav2vec2-base-960h/*.json",
            "wav2vec2-base-960h/model.safetensors",
        ],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch)
        silence = args.silence.resolve() if args.silence else work / "silence.wav"
        if args.silence is None:
            write_silence(silence, speech_frames(speech))
        (work / "pretrained_models").symlink_to(checkpoints, target_is_directory=True)
        prompt = work / "prompt.txt"
        prompt.write_text(args.prompt + "\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                "--nproc-per-node=1",
                str(source / "mtv/sample_video.py"),
                "--base",
                str(source / "configs/cogvideox_5b.yaml"),
                str(source / "configs/inference.yaml"),
                "--seed",
                str(args.seed),
                "--input-file",
                str(prompt),
                "--output-dir",
                str(work),
                "--speech",
                str(speech),
                "--silence",
                str(silence),
            ],
            cwd=work,
            check=True,
        )
        (work / f"00-seed_{args.seed}_with_audio.mp4").replace(output)


if __name__ == "__main__":
    main()
