"""Generate pose-driven videos with the HyperMotion pipeline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


def prepare_source(work, revision):
    archive = work / "source.tar.gz"
    urlretrieve(
        f"https://codeload.github.com/vivoCameraResearch/Hyper-Motion/tar.gz/{revision}",
        archive,
    )
    subprocess.run(
        [
            "tar",
            "-xzf",
            archive,
            "-C",
            work,
            "--strip-components=1",
            f"Hyper-Motion-{revision}/hyper",
        ],
        check=True,
    )


def load_pipeline(config, device, wrap_weights):
    from hyper.models import (
        AutoencoderKLWan,
        CLIPModel,
        WanT5EncoderModel,
        WanTransformer3DModel,
    )
    from hyper.pipeline import WanhyperPipeline
    from hyper.utils.fp8_optimization import (
        convert_model_weight_to_float8,
        convert_weight_dtype_wrapper,
    )
    from hyper.utils.utils import filter_kwargs

    model = Path(snapshot_download(**config["model"]))
    dtype = torch.bfloat16
    transformer = WanTransformer3DModel.from_pretrained(
        str(model),
        transformer_additional_kwargs={
            "transformer_subpath": "./",
            "dict_mapping": {"in_dim": "in_channels", "dim": "hidden_size"},
        },
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    vae = AutoencoderKLWan.from_pretrained(
        str(model / "Wan2.1_VAE.pth"), additional_kwargs=config["vae"]
    ).float()
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(model / "models_t5_umt5-xxl-enc-bf16.pth"),
        additional_kwargs=config["text_encoder"],
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    ).eval()
    image_encoder = (
        CLIPModel.from_pretrained(
            str(model / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth")
        )
        .to(dtype)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(**config["tokenizer"]))
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, config["scheduler"])
    )
    pipeline = WanhyperPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=image_encoder,
    )
    # Eager scalar arithmetic on A100 requires these parameters in BF16.
    convert_model_weight_to_float8(
        transformer,
        exclude_module_name=["modulation", "motion_scale", "space_scale_factor"],
    )
    wrap = wrap_weights or convert_weight_dtype_wrapper
    wrap(transformer, dtype)
    pipeline.enable_model_cpu_offload(device=device)
    return pipeline


def generate(config, requests, device="cuda", wrap_weights=None):
    from hyper.utils.utils import get_video_to_video_latent, save_videos_grid

    pipeline = load_pipeline(config, device, wrap_weights)
    sampling = config["sampling"]
    fps = config["fps"]
    for request in requests:
        control, _, reference, clip = get_video_to_video_latent(
            str(request["control"]),
            video_length=sampling["num_frames"],
            sample_size=[sampling["height"], sampling["width"]],
            fps=fps,
            ref_image=str(request["image"]),
        )
        with torch.no_grad():
            video = pipeline(
                request["prompt"],
                generator=torch.Generator(device=device).manual_seed(request["seed"]),
                control_video=control,
                ref_image=reference,
                clip_image=clip,
                **sampling,
            ).videos
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_videos_grid(video[:, :, 1:], str(output), fps=fps)


def main(*, device="cuda", wrap_weights=None, source=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--requests", type=Path)
    inputs.add_argument("--image", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(row) for row in args.requests.read_text().splitlines()]
    elif args.control and args.prompt and args.output:
        requests = [vars(args)]
    else:
        parser.error("--image requires --control, --prompt and --output")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(8)
    if source is not None:
        sys.path.insert(0, str(source))
        generate(config, requests, device, wrap_weights)
        return

    with TemporaryDirectory(prefix="hypermotion-") as directory:
        prepare_source(Path(directory), config["source_revision"])
        sys.path.insert(0, directory)
        generate(config, requests, device, wrap_weights)


if __name__ == "__main__":
    main()
