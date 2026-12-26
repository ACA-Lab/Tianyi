"""Run LTX-2.3 ICEdit Insight restoration with a video or a repeated reference image."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return [json.loads(line) for line in args.requests.read_text().splitlines()]
    if args.prompt is None or args.output is None:
        parser.error("--video and --image require --prompt and --output")
    return [vars(args)]


def repeat_image(image, video, frames, fps, *, ffmpeg="ffmpeg"):
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            image,
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv444p",
            video,
        ],
        check=True,
    )


def main(*, ffmpeg="ffmpeg", work_dir=None):
    requests = read_requests()
    from run_pipeline import build_pipeline, run_inference

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    prefetch = config["streaming_prefetch_count"]
    pipeline = build_pipeline(
        lora_path=hf_hub_download(**config["adapter"]),
        lora_strength=config["lora_strength"],
        streaming_prefetch_count=prefetch,
        checkpoint_path=hf_hub_download(**config["checkpoint"]),
        upsampler_path=hf_hub_download(**config["upsampler"]),
        gemma_root=str(download_files(**config["gemma"])),
    )
    sampling = config["sampling"]
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work_dir) as directory:
            video = request.get("video")
            if video is None:
                video = Path(directory) / "control.mp4"
                repeat_image(
                    request["image"],
                    video,
                    sampling["num_frames"],
                    sampling["frame_rate"],
                    ffmpeg=ffmpeg,
                )
            run_inference(
                pipeline=pipeline,
                prompt=request["prompt"],
                input_video=str(video),
                output_path=str(output),
                seed=request["seed"],
                streaming_prefetch_count=prefetch,
                **sampling,
            )


if __name__ == "__main__":
    main()
