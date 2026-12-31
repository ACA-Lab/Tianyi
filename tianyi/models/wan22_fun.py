"""Run Wan2.2-Fun video generation using the native VideoX-Fun release."""

import json
from pathlib import Path

import torch
import videox_fun
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from videox_fun.models import AutoencoderKLWan, Wan2_2Transformer3DModel
from videox_fun.models.cache_utils import get_teacache_coefficients
from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
from videox_fun.utils.fp8_optimization import replace_parameters_by_name
from videox_fun.utils.utils import (
    get_image_latent,
    get_image_to_video_latent,
    get_video_to_video_latent,
    save_videos_grid,
)

from tianyi.models.video_diffusion import read_requests, write_rounded_video
from tianyi.models.wan_fun_components import load_components


def load_pipeline(config, source, *, device="cuda", rope_device=None):
    root = Path(snapshot_download(**config["checkpoint"]))
    settings = yaml.safe_load((source / config["architecture"]).read_text())
    options = settings["transformer_additional_kwargs"]

    if config.get("vace"):
        from videox_fun.models import VaceWanTransformer3DModel
        from videox_fun.pipeline.pipeline_wan2_2_vace_fun import Wan2_2VaceFunPipeline

        transformer_class = VaceWanTransformer3DModel
        pipeline = Wan2_2VaceFunPipeline
    elif "control_video" in config:
        from videox_fun.pipeline.pipeline_wan2_2_fun_control import (
            Wan2_2FunControlPipeline,
        )

        transformer_class = Wan2_2Transformer3DModel
        pipeline = Wan2_2FunControlPipeline
    else:
        from videox_fun.pipeline.pipeline_wan2_2_fun_inpaint import (
            Wan2_2FunInpaintPipeline,
        )

        transformer_class = Wan2_2Transformer3DModel
        pipeline = Wan2_2FunInpaintPipeline

    def load_transformer(subpath):
        return transformer_class.from_pretrained(
            str(root / options[subpath]),
            transformer_additional_kwargs=options,
            low_cpu_mem_usage=True,
            torch_dtype=torch.bfloat16,
        )

    low = load_transformer("transformer_low_noise_model_subpath")
    high = None
    if options["transformer_combination_type"] == "moe":
        high = load_transformer("transformer_high_noise_model_subpath")
    vae = {
        "AutoencoderKLWan": AutoencoderKLWan,
        "AutoencoderKLWan3_8": AutoencoderKLWan3_8,
    }[settings["vae_kwargs"]["vae_type"]]
    pipe = pipeline(
        transformer=low, transformer_2=high, **load_components(root, settings, vae)
    )
    if config["placement"] == "sequential":
        for transformer in (low, high) if high is not None else (low,):
            replace_parameters_by_name(transformer, ["modulation"], device=device)
            transformer.freqs = transformer.freqs.to(device=rope_device or device)
        pipe.enable_sequential_cpu_offload(device=device)
    elif config["placement"] == "resident":
        pipe.to(device)
    else:
        pipe.enable_model_cpu_offload(device=device)
    steps = config["sampling"]["num_inference_steps"]
    low.enable_teacache(
        get_teacache_coefficients(config["checkpoint"]["repo_id"]),
        steps,
        **config["teacache"],
    )
    low.enable_cfg_skip(0, steps)
    if high is not None:
        high.share_teacache(transformer=low)
        high.share_cfg_skip(transformer=low)
    if "lora" in config:
        from videox_fun.utils.lora_utils import merge_lora

        weights = config["lora"]
        for component, filename in weights["files"].items():
            path = hf_hub_download(
                repo_id=weights["repo_id"],
                revision=weights["revision"],
                filename=filename,
            )
            pipe = merge_lora(
                pipe,
                path,
                weights["scale"],
                device=device,
                dtype=torch.bfloat16,
                sub_transformer_name=component,
            )
    return pipe


def generate(
    config_path,
    *,
    reset_teacache=False,
    device="cuda:0",
    placement=None,
    rope_device=None,
    generator_device=None,
    inference_context=torch.inference_mode,
):
    config = json.loads(config_path.read_text())
    requests = read_requests(__doc__, image_conditioned=config["image_conditioned"])
    source = Path(videox_fun.__file__).resolve().parents[1]
    if placement is not None:
        config["placement"] = placement
    pipe = load_pipeline(config, source, device=device, rope_device=rope_device)
    params = config["sampling"]
    size = [params["height"], params["width"]]
    frames = params["num_frames"]
    fixed_inputs = {}
    if "control_video" in config:
        control, _, _, _ = get_video_to_video_latent(
            str(source / config["control_video"]),
            video_length=frames,
            sample_size=size,
            fps=config["fps"],
            ref_image=None,
        )
        fixed_inputs["control_video"] = control
    with inference_context():
        for row in requests:
            if reset_teacache:
                pipe.transformer.teacache.reset()
            image = (
                str(row["image"])
                if "image" in row and row["image"] is not None
                else None
            )
            if "control_video" in config:
                fixed_inputs["ref_image"] = get_image_latent(image, sample_size=size)
                image = None
            video, mask, _ = get_image_to_video_latent(
                image, None, video_length=frames, sample_size=size
            )
            result = pipe(
                row["prompt"],
                video=video,
                mask_video=mask,
                generator=torch.Generator(
                    device=generator_device or device
                ).manual_seed(row["seed"]),
                **params,
                **fixed_inputs,
            ).videos
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            if config.get("writer") == "videox":
                save_videos_grid(result, str(output.resolve()), fps=config["fps"])
            else:
                write_rounded_video(
                    result[0].permute(1, 2, 3, 0).float().cpu().numpy(),
                    output,
                    fps=config["fps"],
                )
