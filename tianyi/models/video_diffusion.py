"""Generate Diffusers video clips from single or JSONL requests."""

import argparse
import json
from pathlib import Path


def load_cogvideox(config):
    import torch
    from diffusers import CogVideoXPipeline

    pipe = CogVideoXPipeline.from_pretrained(
        **config["base"], torch_dtype=torch.bfloat16
    )
    if config["vae_tiling"]:
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
    return pipe


def write_video(frames, output, fps, *, format="FFMPEG"):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image

    with imageio.get_writer(
        str(output),
        format=format,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    ) as writer:
        for frame in frames:
            if isinstance(frame, Image.Image):
                frame = frame.convert("RGB")
            writer.append_data(np.asarray(frame))


def write_truncated_video(frames, output, fps):
    import numpy as np

    pixels = ((np.clip(frame, 0, 1) * 255).astype(np.uint8) for frame in frames)
    write_video(pixels, output, fps)


def write_rounded_video(frames, output, fps, *, format="FFMPEG"):
    import numpy as np

    pixels = (np.rint(frame * 255).astype(np.uint8) for frame in frames)
    write_video(pixels, output, fps, format=format)


def parse_video_requests(
    parser, *, image_conditioned=False, image_only=False, audio_conditioned=False
):
    inputs = parser.add_mutually_exclusive_group(required=True)
    if image_only:
        inputs.add_argument("--image", type=Path)
    else:
        inputs.add_argument("--prompt")
    inputs.add_argument("--requests", type=Path)
    if image_conditioned and not image_only:
        parser.add_argument("--image", type=Path)
    if audio_conditioned:
        parser.add_argument("--audio", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(row) for row in args.requests.read_text().splitlines()]
    elif args.output:
        if image_conditioned and not args.image:
            parser.error("--prompt requires --image for image-to-video generation")
        if audio_conditioned and not args.audio:
            parser.error("--prompt requires --audio for audio-conditioned generation")
        requests = [vars(args)]
    else:
        parser.error("a single request requires --output")
    return args, requests


def read_requests(
    description, *, image_conditioned=False, image_only=False, audio_conditioned=False
):
    parser = argparse.ArgumentParser(description=description)
    _, requests = parse_video_requests(
        parser,
        image_conditioned=image_conditioned,
        image_only=image_only,
        audio_conditioned=audio_conditioned,
    )
    return requests


def run_cli(
    load_pipeline,
    config_path,
    save_video=write_video,
    *,
    image_conditioned=False,
    image_only=False,
    prepare_condition=None,
    request_inputs=None,
    offload_device=None,
    placement_override=None,
    resident_device="cuda:0",
    generator_device=None,
    inference_context=None,
    flat_frames=False,
):
    requests = read_requests(
        __doc__, image_conditioned=image_conditioned, image_only=image_only
    )
    import torch
    from huggingface_hub import hf_hub_download

    config = json.loads(config_path.read_text())
    pipe = load_pipeline(config)
    if "lora" in config:
        lora = Path(hf_hub_download(**config["lora"]))
        pipe.load_lora_weights(
            str(lora.parent), weight_name=lora.name, adapter_name=config["adapter_name"]
        )
        pipe.set_adapters([config["adapter_name"]], [config["adapter_scale"]])
    placement = placement_override or config.get("placement", "model")
    offload = {} if offload_device is None else {"device": offload_device}
    if placement in ("model", "model_then_sequential"):
        pipe.enable_model_cpu_offload(**offload)
    if placement in ("sequential", "model_then_sequential"):
        pipe.enable_sequential_cpu_offload(**offload)
    if placement in ("cuda", "resident"):
        pipe.to(resident_device)
    generator_device = generator_device or config["generator_device"]
    with (inference_context or torch.inference_mode)():
        for row in requests:
            generator = torch.Generator(device=generator_device).manual_seed(
                row["seed"]
            )
            inputs = {}
            if not image_only:
                inputs["prompt"] = config.get("prompt_prefix", "") + row["prompt"]
            if image_conditioned or image_only:
                from PIL import Image

                with Image.open(row["image"]) as source:
                    image = source.convert("RGB")
                if config.get("resize_condition_image"):
                    size = (config["sampling"]["width"], config["sampling"]["height"])
                    image = image.resize(size, Image.Resampling.LANCZOS)
                if prepare_condition is None:
                    inputs["image"] = image
                else:
                    inputs.update(prepare_condition(image, config["sampling"]))
            if request_inputs is not None:
                inputs.update(request_inputs(row, config["sampling"]))
            frames = pipe(
                generator=generator,
                **inputs,
                **config["sampling"],
            ).frames
            if not flat_frames:
                frames = frames[0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_video(frames, str(output), fps=config["fps"])
