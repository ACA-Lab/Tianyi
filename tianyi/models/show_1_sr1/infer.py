"""Generate a video with the five-stage Show-1 cascade."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import torch
from diffusers import IFSuperResolutionPipeline, VideoToVideoSDPipeline
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import snapshot_download
from PIL import Image
from showone.pipelines import TextToVideoIFInterpPipeline, TextToVideoIFPipeline
from showone.pipelines.pipeline_t2v_base_pixel import tensor2vid
from showone.pipelines.pipeline_t2v_sr_pixel_cond import (
    TextToVideoIFSuperResolutionPipeline_Cond,
)


def load_pipeline(pipeline_class, checkpoint, **options):
    weights = snapshot_download(**checkpoint)
    pipe = pipeline_class.from_pretrained(weights, torch_dtype=torch.float16, **options)
    pipe.enable_model_cpu_offload()
    return pipe


def interpolate(pipe, keyframes, conditioning, seed, settings):
    batch, channels, count, height, width = keyframes.shape
    stride = settings["stride"]
    frames = keyframes.new_zeros(
        (batch, channels, stride * (count - 1) + 1, height, width)
    )
    noise = randn_tensor(
        (batch, channels, stride + 1, height, width),
        generator=torch.manual_seed(seed),
        device=keyframes.device,
        dtype=keyframes.dtype,
    )
    for index in range(count - 1):
        window = torch.zeros_like(noise)
        window[:, :, 0] = keyframes[:, :, index]
        window[:, :, -1] = keyframes[:, :, index + 1]
        start = stride * index
        frames[:, :, start : start + stride + 1] = pipe(
            pixel_values=window,
            **conditioning,
            num_frames=stride + 1,
            height=height,
            width=width,
            num_inference_steps=settings["steps"],
            guidance_scale=settings["guidance"],
            generator=torch.manual_seed(seed),
            output_type="pt",
            init_noise=noise,
            cond_interpolation=True,
        ).frames
    return frames


def upscale_windows(image_pipe, video_pipe, frames, conditioning, seed, settings):
    batch, channels, count, height, width = frames.shape
    height, width = height * settings["scale"], width * settings["scale"]
    upscaled = frames.new_zeros((batch, channels, count, height, width))
    first_frame = image_pipe(
        image=frames[:, :, 0],
        **conditioning,
        height=height,
        width=width,
        generator=torch.manual_seed(seed),
        output_type="pt",
        **settings["image"],
    ).images.unsqueeze(2)

    window = settings["window"]
    for start in range(0, count - window + 1, window - 1):
        end = start + window
        upscaled[:, :, start:end] = video_pipe(
            image=frames[:, :, start:end],
            **conditioning,
            first_frame_cond=first_frame
            if start == 0
            else upscaled[:, :, start : start + 1],
            height=height,
            width=width,
            generator=torch.manual_seed(seed),
            output_type="pt",
            **settings["video"],
        ).frames
    return upscaled


def generate(pipelines, settings, prompt, seed):
    base, interpolation, image_sr, video_sr, final_sr = pipelines
    positive, negative = base.encode_prompt(prompt)
    conditioning = {"prompt_embeds": positive, "negative_prompt_embeds": negative}
    keyframes = base(
        **conditioning,
        generator=torch.manual_seed(seed),
        output_type="pt",
        **settings["keyframes"],
    ).frames
    frames = interpolate(
        interpolation, keyframes, conditioning, seed, settings["interpolation"]
    )
    frames = upscale_windows(
        image_sr, video_sr, frames, conditioning, seed, settings["sr1"]
    )
    video = [
        Image.fromarray(frame).resize(tuple(settings["size"]))
        for frame in tensor2vid(frames.clone())
    ]
    final_frames = final_sr(
        prompt,
        video=video,
        generator=torch.manual_seed(seed),
        output_type="pt",
        **settings["sr2"],
    ).frames
    return tensor2vid(final_frames.clone())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/show-1.mp4"))
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sources = config["checkpoints"]
    pipelines = (
        load_pipeline(TextToVideoIFPipeline, sources["base"], variant="fp16"),
        load_pipeline(
            TextToVideoIFInterpPipeline, sources["interpolation"], variant="fp16"
        ),
        load_pipeline(
            IFSuperResolutionPipeline,
            sources["image_sr"],
            text_encoder=None,
            variant="fp16",
        ),
        load_pipeline(TextToVideoIFSuperResolutionPipeline_Cond, sources["sr1"]),
        load_pipeline(VideoToVideoSDPipeline, sources["sr2"]),
    )
    pipelines[-1].enable_vae_slicing()
    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]
    settings = config["sampling"]
    for request in requests:
        frames = generate(pipelines, settings, request["prompt"], request["seed"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            output,
            frames,
            fps=settings["fps"],
            codec="libx264",
            quality=8,
            macro_block_size=None,
        )


if __name__ == "__main__":
    main()
