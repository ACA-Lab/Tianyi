"""Run the Wan2.1-Fun Control and InP pipelines on text prompts."""

import json
from pathlib import Path

import torch
import videox_fun
import yaml
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from videox_fun.models import (
    AutoencoderKLWan,
    CLIPModel,
    WanT5EncoderModel,
    WanTransformer3DModel,
)
from videox_fun.models.cache_utils import get_teacache_coefficients
from videox_fun.pipeline.pipeline_wan_fun_control import WanFunControlPipeline
from videox_fun.pipeline.pipeline_wan_fun_inpaint import WanFunInpaintPipeline
from videox_fun.utils.fp8_optimization import replace_parameters_by_name
from videox_fun.utils.utils import filter_kwargs, get_image_to_video_latent

from tianyi.models.video_diffusion import read_requests, write_rounded_video


def load_pipeline(config):
    root = Path(snapshot_download(**config["checkpoint"]))
    source_root = Path(videox_fun.__file__).resolve().parents[1]
    settings = yaml.safe_load(
        (source_root / "config/wan2.1/wan_civitai.yaml").read_text()
    )
    dtype = torch.bfloat16
    transformer_options = settings["transformer_additional_kwargs"]
    transformer = WanTransformer3DModel.from_pretrained(
        str(root / transformer_options["transformer_subpath"]),
        transformer_additional_kwargs=transformer_options,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    vae_options = settings["vae_kwargs"]
    vae = AutoencoderKLWan.from_pretrained(
        str(root / vae_options["vae_subpath"]), additional_kwargs=vae_options
    ).to(dtype)
    text_options = settings["text_encoder_kwargs"]
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(root / text_options["text_encoder_subpath"]),
        additional_kwargs=text_options,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    ).eval()
    clip_encoder = (
        CLIPModel.from_pretrained(
            str(root / settings["image_encoder_kwargs"]["image_encoder_subpath"])
        )
        .to(dtype)
        .eval()
    )
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, settings["scheduler_kwargs"])
    )
    pipeline = (
        WanFunInpaintPipeline
        if config["pipeline"] == "inpaint"
        else WanFunControlPipeline
    )
    pipe = pipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=AutoTokenizer.from_pretrained(
            root / text_options["tokenizer_subpath"]
        ),
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=clip_encoder,
    )
    if config["placement"] == "sequential":
        replace_parameters_by_name(transformer, ["modulation"], device="cuda")
        transformer.freqs = transformer.freqs.to(device="cuda")
        pipe.enable_sequential_cpu_offload(device="cuda")
    elif config["placement"] == "model":
        pipe.enable_model_cpu_offload(device="cuda")
    else:
        pipe.to("cuda")
    steps = config["sampling"]["num_inference_steps"]
    if "teacache" in config:
        coefficients = get_teacache_coefficients(config["checkpoint"]["repo_id"])
        transformer.enable_teacache(coefficients, steps, **config["teacache"])
    transformer.enable_cfg_skip(0, steps)
    return pipe


def generate(config_path):
    requests = read_requests(__doc__)
    config = json.loads(config_path.read_text())
    pipe = load_pipeline(config)
    params = config["sampling"]
    inputs = {}
    if config["pipeline"] == "inpaint":
        video, mask, clip_image = get_image_to_video_latent(
            None, None, params["num_frames"], [params["height"], params["width"]]
        )
        inputs = {"video": video, "mask_video": mask, "clip_image": clip_image}
    elif "camera_trajectory" in config:
        from videox_fun.data.utils import process_pose_file

        source_root = Path(videox_fun.__file__).resolve().parents[1]
        poses = process_pose_file(
            str(source_root / config["camera_trajectory"]),
            params["width"],
            params["height"],
        )
        inputs = {
            "control_camera_video": poses[: params["num_frames"]]
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
        }
    with torch.inference_mode():
        for row in requests:
            frames = pipe(
                row["prompt"],
                generator=torch.Generator(device="cuda").manual_seed(row["seed"]),
                **params,
                **inputs,
            ).videos[0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_rounded_video(
                frames.permute(1, 2, 3, 0).float().cpu().numpy(),
                output,
                fps=config["fps"],
            )
