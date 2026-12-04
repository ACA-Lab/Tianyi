"""Animate a source image with the SVD-XT 1.1 TensorRT pipeline."""

import fcntl
import json
from pathlib import Path

import models
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from utilities import PIPELINE_TYPE

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests, write_video


def load_pipeline(config, seed):
    base = download_files(**config["base"])
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    # The demo uses the same local framework snapshot for the encoder, VAE and scheduler.
    models.get_path = lambda version, pipeline: str(base)
    from stable_video_diffusion_pipeline import StableVideoDiffusionPipeline

    cache = Path(torch.hub.get_dir()) / "svd-xt-1.1-trt8.6.1-384x640"
    onnx_dir = cache / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    framework_dir = str(cache / "framework")
    height, width = config["height"], config["width"]
    pipe = StableVideoDiffusionPipeline(
        version="svd-xt-1.1",
        pipeline_type=PIPELINE_TYPE.IMG2VID,
        max_batch_size=1,
        denoising_steps=config["denoising_steps"],
        seed=seed,
        min_guidance_scale=config["min_guidance_scale"],
        max_guidance_scale=config["max_guidance_scale"],
        decode_chunk_size=config["decode_chunk_size"],
        output_dir=str(cache),
        framework_model_dir=framework_dir,
    )
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        onnx = onnx_dir / "unet-temp.opt"
        if not onnx.is_symlink():
            onnx.symlink_to(checkpoint / "unet-temp.opt", target_is_directory=True)
        pipe.initialize(
            str(cache / "engine"),
            framework_dir,
            str(onnx_dir),
            onnx_opset=18,
            opt_batch_size=1,
            opt_image_height=height,
            opt_image_width=width,
            static_batch=True,
            static_shape=True,
        )
    return pipe


def main():
    requests = read_requests(__doc__, image_only=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = load_pipeline(config, requests[0]["seed"])
    height, width = config["height"], config["width"]
    for request in requests:
        pipe.seed = request["seed"]
        pipe.generator = torch.Generator(device="cuda").manual_seed(pipe.seed)
        with Image.open(request["image"]) as source:
            image = source.convert("RGB").resize((width, height))
        frames, _ = pipe.infer(
            image,
            height,
            width,
            fps=config["conditioning_fps"],
            motion_bucket_id=config["motion_bucket_id"],
            noise_aug_strength=config["noise_aug_strength"],
            save_video=False,
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames[0], output, config["output_fps"])


if __name__ == "__main__":
    main()
