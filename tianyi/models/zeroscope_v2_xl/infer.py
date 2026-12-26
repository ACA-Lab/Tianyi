"""Generate a 576w clip and refine it with Zeroscope v2 XL."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from decord import VideoReader, cpu
from diffusers import (
    DPMSolverMultistepScheduler,
    TextToVideoSDPipeline,
    VideoToVideoSDPipeline,
)
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.video_diffusion import read_requests


def load_pipeline(checkpoint, pipeline_class, prepare):
    pipe = pipeline_class.from_pretrained(
        snapshot_download(**checkpoint),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return prepare(pipe)


def prepare_pipeline(pipe):
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.unet.enable_forward_chunking(chunk_size=1, dim=1)
    return pipe


def base_videos(requests, directory, config, prepare):
    pipe = load_pipeline(config["base"], TextToVideoSDPipeline, prepare)
    for index, row in enumerate(requests):
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        frames = pipe(
            row["prompt"], generator=generator, **config["base_sampling"]
        ).frames
        export_to_video(frames, str(directory / f"{index}.mp4"))


def refine_videos(requests, directory, config, prepare):
    pipe = load_pipeline(config["xl"], VideoToVideoSDPipeline, prepare)
    for index, row in enumerate(requests):
        clip = VideoReader(str(directory / f"{index}.mp4"), ctx=cpu(0), num_threads=1)
        video = [
            Image.fromarray(frame).resize(config["xl_size"], Image.Resampling.BICUBIC)
            for frame in clip.get_batch(list(range(len(clip)))).asnumpy()
        ]
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        frames = pipe(
            row["prompt"], video=video, generator=generator, **config["xl_sampling"]
        ).frames
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output))


@torch.inference_mode()
def main(prepare=prepare_pipeline, backend=torch.cuda):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        base_videos(requests, directory, config, prepare)
        gc.collect()
        backend.empty_cache()
        refine_videos(requests, directory, config, prepare)


if __name__ == "__main__":
    main()
