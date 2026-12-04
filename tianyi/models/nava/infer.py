"""Generate synchronized video and audio with the NAVA FP8 checkpoint."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/nava")
REPO_ID = "baidu/NAVA"
REVISION = "16c20287c79c0085ebc8213ca7894701948891f0"
CHECKPOINT = "NAVA_fp8.safetensors"
ASSETS = (
    CHECKPOINT,
    "Wan2.2-TI2V-5B/Wan2.2_VAE.pth",
    "Wan2.2-TI2V-5B/google/umt5-xxl/spiece.model",
    "Wan2.2-TI2V-5B/google/umt5-xxl/tokenizer.json",
    "Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
    "params/LTX2/ltx-2.3-22b-dev_audio_vae.safetensors",
)


def generate(prompt, seed, output, weights, config):
    with TemporaryDirectory(prefix="nava-") as temp:
        work = Path(temp)
        data = work / "prompt.jsonl"
        data.write_text(json.dumps({"prompt": prompt}) + "\n", encoding="utf-8")
        config_path = work / "inference.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        # The CLI takes latent frames. The Wan VAE decodes 37 to 145 frames.
        subprocess.run(
            [
                sys.executable,
                SOURCE / "inference_nava.py",
                "--config",
                config_path,
                "--ckpt",
                weights / CHECKPOINT,
                "--weight_dtype",
                "fp8_e4m3fn",
                "--out_dir",
                work,
                "--data_format",
                "json",
                "--data_file",
                data,
                "--num_samples",
                "1",
                "--width",
                "1280",
                "--height",
                "704",
                "--frames",
                "37",
                "--fps",
                "24",
                "--steps",
                "50",
                "--save_sample",
                "--gen_turn",
                "1",
                "--t5_offload",
                "--vae_tiling",
                "--vae_tile_size",
                "22",
                "40",
                "--vae_tile_stride",
                "14",
                "26",
                "--seed",
                str(seed),
            ],
            cwd=SOURCE,
            check=True,
        )
        (clip,) = work.glob("*-av-0.mp4")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(clip, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/nava.mp4"))
    args = parser.parse_args()

    weights = Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=ASSETS))
    config = yaml.safe_load(Path(__file__).with_name("inference.yaml").read_text())
    config["model"]["ckpt_dir"] = str(weights)
    config["model"]["audio_vae_ckpt_dir"] = str(weights / "params")
    if args.requests:
        with args.requests.open(encoding="utf-8") as requests:
            for line in requests:
                request = json.loads(line)
                generate(
                    request["prompt"],
                    request["seed"],
                    Path(request["output"]),
                    weights,
                    config,
                )
    else:
        generate(args.prompt, args.seed, args.output, weights, config)


if __name__ == "__main__":
    main()
