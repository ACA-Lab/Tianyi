"""Generate a MultiTalk clip from a portrait, speech audio and a prompt."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

BASE = "Wan-AI/Wan2.1-I2V-14B-480P"
TARGET = "MeiGen-AI/MeiGen-MultiTalk"
AUDIO = "TencentGameMate/chinese-wav2vec2-base"
INDEX = "diffusion_pytorch_model.safetensors.index.json"


def checkpoints(composite):
    base = Path(
        snapshot_download(
            BASE,
            revision="6b73f84e66371cdfe870c72acd6826e1d61cf279",
            allow_patterns=[
                "config.json",
                "diffusion_pytorch_model-*.safetensors",
                "*.pth",
                "google/umt5-xxl/*",
                "xlm-roberta-large/*",
            ],
        )
    )
    target = Path(
        snapshot_download(
            TARGET,
            revision="b3ccbea2f68c89fafb277b9bd907905fff7a9337",
            allow_patterns=[INDEX, "multitalk.safetensors"],
        )
    )
    for asset in base.iterdir():
        if asset.name != INDEX:
            (composite / asset.name).symlink_to(asset)
    for name in (INDEX, "multitalk.safetensors"):
        (composite / name).symlink_to(target / name)
    return snapshot_download(
        AUDIO,
        revision="3991242c806928916fff4a8c0e4f76acf661b743",
        allow_patterns=["*.json", "pytorch_model.bin"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.suffix != ".mp4":
        parser.error("--output must end in .mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="multitalk-") as directory:
        work = Path(directory)
        model = work / "model"
        model.mkdir()
        audio_encoder = checkpoints(model)
        request = work / "input.json"
        request.write_text(
            json.dumps(
                {
                    "prompt": args.prompt,
                    "cond_image": str(args.image.resolve()),
                    "cond_audio": {"person1": str(args.audio.resolve())},
                }
            )
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "generate_multitalk",
                "--task",
                "multitalk-14B",
                "--size",
                "multitalk-480",
                "--ckpt_dir",
                model,
                "--wav2vec_dir",
                audio_encoder,
                "--input_json",
                request,
                "--audio_mode",
                "localfile",
                "--sample_steps",
                "40",
                "--frame_num",
                "49",
                "--motion_frame",
                "25",
                "--mode",
                "clip",
                "--num_persistent_param_in_dit",
                "0",
                "--base_seed",
                str(args.seed),
                "--sample_text_guide_scale",
                "5.0",
                "--sample_audio_guide_scale",
                "4.0",
                "--color_correction_strength",
                "1.0",
                "--use_teacache",
                "--save_file",
                str(output.with_suffix("")),
                "--audio_save_dir",
                work / "audio_embeddings",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
