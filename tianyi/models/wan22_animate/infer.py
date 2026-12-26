"""Animate a reference image from a driving video with the native Wan2.2 pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path("/opt/tianyi/wan22-animate")
PREPROCESS = SOURCE / "wan/modules/animate/preprocess"
MODEL = {
    "repo_id": "Wan-AI/Wan2.2-Animate-14B",
    "revision": "cb93a225fbaf1ca100f54e79da8f994995b689b3",
}
POSE_WEIGHTS = [
    "process_checkpoint/det/yolov10m.onnx",
    "process_checkpoint/pose2d/vitpose_h_wholebody.onnx/*",
]


def pad_fixture(source, output, area, rows):
    import cv2
    from utils import resize_by_area

    ref = cv2.imread(str(source / "src_ref.png"))
    ref = resize_by_area(ref[..., ::-1], area, divisor=16)
    ref = cv2.copyMakeBorder(ref, rows, rows, 0, 0, cv2.BORDER_CONSTANT)
    if not cv2.imwrite(str(output / "src_ref.png"), ref[..., ::-1]):
        raise OSError(f"Cannot write reference image in {output}")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source / "src_pose.mp4"),
            "-vf",
            f"pad=iw:ih+{2 * rows}:0:{rows}:color=black",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            str(output / "src_pose.mp4"),
        ],
        check=True,
    )
    (output / "src_face.mp4").symlink_to(source / "src_face.mp4")


def preprocess(weights, image, driver, area, work):
    source = work / "preprocess"
    subprocess.run(
        [
            sys.executable,
            str(PREPROCESS / "preprocess_data.py"),
            "--ckpt_path",
            str(weights / "process_checkpoint"),
            "--video_path",
            str(driver.resolve()),
            "--refer_path",
            str(image.resolve()),
            "--save_path",
            str(source),
            "--resolution_area",
            *map(str, area),
            "--fps",
            "30",
        ],
        cwd=work,
        check=True,
    )
    return source


def animate(args, *, fixture=None):
    from huggingface_hub import snapshot_download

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
    with TemporaryDirectory(prefix="wan-animate-") as directory:
        work = Path(directory)
        if fixture is None:
            source = preprocess(weights, args.image, args.driver, args.area, work)
            if args.padding_rows:
                padded = work / "letterbox"
                padded.mkdir()
                pad_fixture(
                    source, padded, args.area[0] * args.area[1], args.padding_rows
                )
                source = padded
        else:
            source = fixture

        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=4",
                str(SOURCE / "generate.py"),
                "--task",
                "animate-14B",
                "--ckpt_dir",
                str(weights),
                "--src_root_path",
                str(source),
                "--refert_num",
                "1",
                "--dit_fsdp",
                "--t5_fsdp",
                "--ulysses_size",
                "4",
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


def main():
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
    animate(parser.parse_args())


if __name__ == "__main__":
    main()
