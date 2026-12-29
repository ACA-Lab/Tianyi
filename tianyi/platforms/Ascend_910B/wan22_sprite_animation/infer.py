"""Animate a sprite with the high- and low-noise Wan2.2 adapters."""

import json
import shutil
from pathlib import Path

import torch

from tianyi.models.png_video import encode_frames
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B import comfy_quantization
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import lookup, wan_workspace
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


@torch.inference_mode()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[3] / "models" / "wan22_sprite_animation"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    config["server_args"][:0] = [
        "--disable-dynamic-vram",
        "--disable-pinned-memory",
        "--use-pytorch-cross-attention",
    ]
    with (
        wan_workspace(config, graph["86"]["inputs"]["sampler_name"]) as (work, nodes),
        cpu_generator(),
    ):
        import comfy.float
        from ltx_video.quantization import stochastic_rounding_fp8

        comfy_quantization.install()
        # Keep LoRA rounding on the NPU until the final FP16 to FP8 cast.
        comfy.float._ck_stochastic_rounding_fp8 = stochastic_rounding_fp8
        models = {}
        for row in requests:
            source = Path(row["image"])
            name = "reference" + source.suffix
            shutil.copyfile(source, work / "input" / name)
            graph["97"]["inputs"]["image"] = name
            graph["93"]["inputs"]["text"] = row["prompt"]
            graph["86"]["inputs"]["noise_seed"] = row["seed"]
            frames = render_frames(graph, lookup, models, save_node="120")
            saved = nodes.SaveImage().save_images(frames, "sprite")
            paths = [
                work / "output" / item["subfolder"] / item["filename"]
                for item in saved["ui"]["images"]
            ]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            encode_frames(
                paths, target, fps=16, crf=18, ffmpeg="/opt/ffmpeg44/bin/ffmpeg"
            )
            for path in paths:
                path.unlink()


if __name__ == "__main__":
    main()
