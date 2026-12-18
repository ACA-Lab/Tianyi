"""Animate a portrait with LongCat Video Avatar 1.5 on a single C500."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

from huggingface_hub.constants import HF_HOME

from tianyi.models.longcat_avatar_mlx.infer import SOURCE
from tianyi.models.longcat_avatar_mlx.weights import weights
from tianyi.models.video_diffusion import parse_video_requests


def generate(model, request, position, work):
    descriptor = work / "input.json"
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
    manifest = work / "inputs.json"
    manifest.write_text(json.dumps([str(descriptor)]))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=1",
            str(SOURCE / "run_demo_avatar_single_audio_to_video.py"),
            "--input_json_list",
            manifest,
            "--output_dir",
            work,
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
            "1",
            "--checkpoint_dir",
            model,
            "--model_type",
            "avatar-v1.5",
            "--use_distill",
        ],
        cwd=work,
        check=True,
    )
    return work / f"position_{position:03d}" / "ai2v_demo_1.mp4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    if args.requests is None and args.audio is None:
        parser.error("--prompt requires --audio")

    model = weights(Path(HF_HOME) / "longcat-avatar-cuda")
    os.environ.update(
        NCCL_SOCKET_IFNAME="lo",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        TORCH_NCCL_BLOCKING_WAIT="1",
        NUMBA_CACHE_DIR="/tmp/numba",
    )
    for position, request in enumerate(requests):
        output = Path(request["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            video = generate(model, request, position, Path(directory))
            move(video, output)


if __name__ == "__main__":
    main()
