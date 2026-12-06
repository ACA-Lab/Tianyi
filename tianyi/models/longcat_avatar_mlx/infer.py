"""Generate LongCat Avatar clips with the merged checkpoint on four A100s."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

from huggingface_hub.constants import HF_HOME

from tianyi.models.longcat_avatar_mlx.weights import weights

SOURCE = Path("/opt/tianyi/longcat-avatar")


def generate(requests, model, work):
    descriptors = []
    for position, request in enumerate(requests):
        descriptor = work / f"input-{position:03d}.json"
        descriptor.write_text(
            json.dumps(
                {
                    "position": position,
                    "seed": request["seed"],
                    "prompt": request["prompt"],
                    "cond_image": str(Path(request["image"]).resolve()),
                    "cond_audio": {"person1": str(Path(request["audio"]).resolve())},
                }
            )
        )
        descriptors.append(str(descriptor))
    manifest = work / "inputs.json"
    manifest.write_text(json.dumps(descriptors))
    generated = work / "videos"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            str(SOURCE / "run_demo_avatar_single_audio_to_video.py"),
            "--input_json_list",
            manifest,
            "--output_dir",
            generated,
            "--resolution",
            "480p",
            "--num_segments",
            "1",
            "--num_inference_steps",
            "8",
            "--ref_img_index",
            "10",
            "--mask_frame_range",
            "3",
            "--text_guidance_scale",
            "4.0",
            "--audio_guidance_scale",
            "4.0",
            "--stage_1",
            "ai2v",
            "--context_parallel_size",
            "4",
            "--checkpoint_dir",
            model,
            "--model_type",
            "avatar-v1.5",
            "--use_distill",
        ],
        cwd=work,
        check=True,
    )
    for position, request in enumerate(requests):
        video = generated / f"position_{position:03d}" / "ai2v_demo_1.mp4"
        output = Path(request["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        move(video, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image")
    mode.add_argument("--requests", type=Path)
    parser.add_argument("--audio")
    parser.add_argument("--prompt")
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.audio is None or args.prompt is None or args.output is None:
            parser.error("--image requires --audio, --prompt and --output")
        requests = [
            dict(
                image=args.image,
                audio=args.audio,
                prompt=args.prompt,
                output=args.output,
                seed=args.seed,
            )
        ]
    model = weights(Path(HF_HOME) / "longcat-avatar-cuda")
    # Keep temporary videos on the same filesystem as their destination.
    parent = Path(requests[0]["output"]).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="longcat-avatar-", dir=parent) as directory:
        generate(requests, model, Path(directory))


if __name__ == "__main__":
    main()
