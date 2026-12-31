"""Animate a reference image with LTXV 0.9.7 Distilled Q4_K_M."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import imageio_ffmpeg
import torch
from PIL import Image

from tianyi.models.comfy_video import image_requests
from tianyi.models.ltxv_webp import encode_rgb_h264
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_ltx import ancestral_sampler
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.ltxv import input_image, load_workflow


def png_frames(directory):
    for path in sorted(directory.glob("*.png")):
        with Image.open(path) as image:
            yield image
        path.unlink()


@torch.inference_mode()
def main():
    requests = image_requests(__doc__)
    use_fp32()
    with TemporaryDirectory() as directory, cpu_generator():
        work = Path(directory)
        graph, resolve = load_workflow(work, "ltxv_097_distilled_q4_k_m")
        import comfy.k_diffusion.sampling as sampling
        import nodes
        from gguf_nodes.nodes import UnetLoaderGGUF

        handlers = {"UnetLoaderGGUF": UnetLoaderGGUF().load_unet}
        models = {}
        save = nodes.SaveImage()
        with patch.object(sampling, "default_noise_sampler", ancestral_sampler):
            for index, row in enumerate(requests):
                graph["7"]["inputs"]["image"] = input_image(work, row, index)
                graph["4"]["inputs"]["text"] = row["prompt"]
                graph["11"]["inputs"]["noise_seed"] = row["seed"]
                frames = render_frames(
                    graph, resolve, models, save_node="13", handlers=handlers
                )
                save.save_images(frames, graph["13"]["inputs"]["filename_prefix"])
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                encode_rgb_h264(
                    png_frames(work / "output"),
                    (768, 512),
                    output,
                    fps=24,
                    crf=18,
                    faststart=True,
                    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
                )


if __name__ == "__main__":
    main()
