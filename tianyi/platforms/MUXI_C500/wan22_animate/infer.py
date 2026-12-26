"""Drive Wan2.2 Animate on one C500 with the T5 encoder on CPU."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.wan22_animate.infer import (
    MODEL,
    POSE_WEIGHTS,
    PREPROCESS,
    SOURCE,
    pad_fixture,
)


def prepare(args, weights, work):
    source = work / "preprocess"
    subprocess.run(
        [
            sys.executable,
            str(PREPROCESS / "preprocess_data.py"),
            "--ckpt_path",
            str(weights / "process_checkpoint"),
            "--video_path",
            str(args.driver.resolve()),
            "--refer_path",
            str(args.image.resolve()),
            "--save_path",
            str(source),
            "--resolution_area",
            *map(str, args.area),
            "--fps",
            "30",
        ],
        cwd=work,
        check=True,
    )
    if not args.padding_rows:
        return source
    padded = work / "letterbox"
    padded.mkdir()
    pad_fixture(source, padded, args.area[0] * args.area[1], args.padding_rows)
    return padded


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="视频中的人在做动作")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=77)
    parser.add_argument(
        "--area", type=int, nargs=2, default=(1280, 720), metavar=("WIDTH", "HEIGHT")
    )
    parser.add_argument("--padding-rows", type=int, default=0)
    args = parser.parse_args()
    weights = Path(
        snapshot_download(
            **MODEL,
            allow_patterns=[
                "config.json",
                "diffusion_pytorch_model*",
                "Wan2.1_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                "google/umt5-xxl/*",
                "xlm-roberta-large/*",
                *POSE_WEIGHTS,
            ],
        )
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        source = prepare(args, weights, work)
        subprocess.run(
            [
                sys.executable,
                str(SOURCE / "generate.py"),
                "--task",
                "animate-14B",
                "--ckpt_dir",
                str(weights),
                "--src_root_path",
                str(source),
                "--refert_num",
                "1",
                "--ulysses_size",
                "1",
                "--t5_cpu",
                "--convert_model_dtype",
                "--offload_model",
                "True",
                "--base_seed",
                str(args.seed),
                "--size",
                "1280*720",
                "--frame_num",
                str(args.frames),
                "--sample_solver",
                "unipc",
                "--sample_steps",
                "20",
                "--sample_shift",
                "5.0",
                "--sample_guide_scale",
                "1.0",
                "--prompt",
                args.prompt,
                "--save_file",
                str(output),
            ],
            cwd=work,
            check=True,
        )


if __name__ == "__main__":
    main()
