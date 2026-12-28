"""Generate a short SANA-WM video using the author's demo camera trajectory."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyrallis
import torch
from huggingface_hub import snapshot_download
from inference_video_scripts.wm.inference_sana_wm import (
    GenerationParams,
    InferenceConfig,
    RefinerSettings,
    SanaWMPipeline,
    get_root_logger,
    load_intrinsics,
    resize_and_center_crop,
    transform_intrinsics_for_crop,
    write_video,
)
from PIL import Image

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests

CAMERA = Path("/opt/tianyi/sana-wm/asset/sana_wm")


def load_pipeline(recipe, logger, *, device="cuda:0"):
    root = Path(snapshot_download(**recipe["checkpoint"]))
    os.environ["SANA_GEMMA_PATH"] = str(download_files(**recipe["gemma"]))
    config = pyrallis.parse(
        config_class=InferenceConfig, config_path=str(root / "config.yaml"), args=[]
    )
    config.vae.vae_pretrained = str(root)
    return SanaWMPipeline(
        config=config,
        model_path=str(root / "dit/sana_wm_1600m_720p.safetensors"),
        device=torch.device(device),
        refiner=RefinerSettings(
            root=root / "refiner", gemma_root=root / "refiner/text_encoder"
        ),
        offload_vae=True,
        offload_refiner=True,
        logger=logger,
    )


def run(*, device="cuda:0", camera=CAMERA):
    requests = read_requests(__doc__, image_conditioned=True)
    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = recipe["sampling"]
    length = sampling["num_frames"]
    poses = np.load(camera / "demo_0_pose.npy")[:length].astype(np.float32)
    intrinsics = load_intrinsics(camera / "demo_0_intrinsics.npy", length)
    logger = get_root_logger()
    pipe = load_pipeline(recipe, logger, device=device)

    for request in requests:
        # The refiner releases Stage 1. Restore it with the author loaders for the next clip.
        if pipe.model is None:
            pipe._build_vae()
            pipe._build_text_encoder()
            pipe._build_model(pipe._model_path)

        with Image.open(request["image"]) as image:
            crop, source_size, resized_size, offset = resize_and_center_crop(
                image.convert("RGB")
            )
        cameras = transform_intrinsics_for_crop(
            intrinsics, source_size, resized_size, offset
        )
        params = GenerationParams(seed=request["seed"], **sampling)
        result = pipe.generate(crop, request["prompt"], poses, cameras, params)
        video = result["video"]
        if len(video) != length - 1:
            raise ValueError(f"Expected {length - 1} refined frames, got {len(video)}")
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as work:
            written = write_video(Path(work), output.stem, video, params.fps, logger)
            written.replace(output)


if __name__ == "__main__":
    run()
