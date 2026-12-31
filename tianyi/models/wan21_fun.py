"""Run the Wan2.1-Fun Control and InP pipelines on text prompts and optional first frames."""

import json
from pathlib import Path

import torch
import videox_fun
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from videox_fun.models import (
    AutoencoderKLWan,
    CLIPModel,
    WanTransformer3DModel,
)
from videox_fun.models.cache_utils import get_teacache_coefficients
from videox_fun.pipeline.pipeline_wan_fun_control import WanFunControlPipeline
from videox_fun.pipeline.pipeline_wan_fun_inpaint import WanFunInpaintPipeline
from videox_fun.utils.fp8_optimization import replace_parameters_by_name
from videox_fun.utils.utils import (
    get_image_to_video_latent,
    get_video_to_video_latent,
    save_videos_grid,
)

from tianyi.models.video_diffusion import read_requests, write_rounded_video
from tianyi.models.wan_fun_components import load_components


def load_pipeline(config, device="cuda", *, keep_rotary_on_cpu=False):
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
    components = load_components(root, settings, AutoencoderKLWan)
    clip_encoder = (
        CLIPModel.from_pretrained(
            str(root / settings["image_encoder_kwargs"]["image_encoder_subpath"])
        )
        .to(dtype)
        .eval()
    )
    pipeline = (
        WanFunInpaintPipeline
        if config["pipeline"] == "inpaint"
        else WanFunControlPipeline
    )
    pipe = pipeline(
        transformer=transformer, clip_image_encoder=clip_encoder, **components
    )
    if config["placement"] == "sequential":
        replace_parameters_by_name(transformer, ["modulation"], device=device)
        if not keep_rotary_on_cpu:
            transformer.freqs = transformer.freqs.to(device=device)
        pipe.enable_sequential_cpu_offload(device=device)
    elif config["placement"] == "model":
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    steps = config["sampling"]["num_inference_steps"]
    if "teacache" in config:
        coefficients = get_teacache_coefficients(config["checkpoint"]["repo_id"])
        transformer.enable_teacache(coefficients, steps, **config["teacache"])
    transformer.enable_cfg_skip(0, steps)
    if "lora" in config:
        from videox_fun.utils.lora_utils import merge_lora

        pipe = merge_lora(
            pipe,
            hf_hub_download(**config["lora"]),
            config["lora_scale"],
            device=device,
            dtype=dtype,
        )
    return pipe


def inpaint_inputs(image, params):
    video, mask, clip_image = get_image_to_video_latent(
        image, None, params["num_frames"], [params["height"], params["width"]]
    )
    return {"video": video, "mask_video": mask, "clip_image": clip_image}


def generate(
    config_path, device="cuda", *, placement=None, keep_rotary_on_cpu=False, writer=None
):
    config = json.loads(config_path.read_text())
    if placement is not None:
        config["placement"] = placement
    if writer is None:
        writer = config.get("writer")
    image_conditioned = config.get("image_conditioned", False)
    requests = read_requests(__doc__, image_conditioned=image_conditioned)
    pipe = load_pipeline(config, device, keep_rotary_on_cpu=keep_rotary_on_cpu)
    params = config["sampling"]
    inputs = {}
    if "control_video" in config:
        source_root = Path(videox_fun.__file__).resolve().parents[1]
        control, _, _, _ = get_video_to_video_latent(
            str(source_root / config["control_video"]),
            video_length=params["num_frames"],
            sample_size=[params["height"], params["width"]],
            fps=config["fps"],
            ref_image=None,
        )
        inputs = {"control_video": control}
    elif config["pipeline"] == "inpaint" and not image_conditioned:
        inputs = inpaint_inputs(None, params)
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
            if image_conditioned:
                inputs = inpaint_inputs(str(row["image"]), params)
            frames = pipe(
                row["prompt"],
                generator=torch.Generator(device=device).manual_seed(row["seed"]),
                **params,
                **inputs,
            ).videos
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            if writer == "videox":
                save_videos_grid(frames, str(output.resolve()), fps=config["fps"])
            else:
                write_rounded_video(
                    frames[0].permute(1, 2, 3, 0).float().cpu().numpy(),
                    output,
                    fps=config["fps"],
                )
