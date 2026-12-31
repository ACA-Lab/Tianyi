"""Generate camera-conditioned video with the DreamX-World-5B-Cam checkpoint."""

import json
from pathlib import Path

from tianyi.models.video_diffusion import read_requests, write_rounded_video

SOURCE_CONFIG = Path("/opt/tianyi/dreamx-world/configs/wan2.2/wan_ti2v_5b.yaml")


def load_pipeline(recipe, *, device="cuda", offload=True):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from huggingface_hub import snapshot_download
    from models import AutoencoderKLWan3_8, Wan2_2Transformer3DModel, WanT5EncoderModel
    from omegaconf import OmegaConf
    from pipeline.pipeline_dreamxworld import Wan2_2_CameraPipeline
    from transformers import AutoTokenizer
    from utils.utils import filter_kwargs

    from tianyi.models.modelscope_files import download_files

    checkpoint = snapshot_download(**recipe["checkpoint"])
    wan = download_files(**recipe["wan"])
    config = OmegaConf.to_container(OmegaConf.load(SOURCE_CONFIG))
    transformer_config = config["transformer_additional_kwargs"]
    transformer_config.update(cam_method="prope", add_control_adapter=True)
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        checkpoint,
        transformer_additional_kwargs=transformer_config,
        torch_dtype=torch.bfloat16,
    )
    vae_config = config["vae_kwargs"]
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(wan / vae_config["vae_subpath"]), additional_kwargs=vae_config
    ).to(torch.bfloat16)
    text_config = config["text_encoder_kwargs"]
    tokenizer = AutoTokenizer.from_pretrained(wan / text_config["tokenizer_subpath"])
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(wan / text_config["text_encoder_subpath"]),
        additional_kwargs=text_config,
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16,
    ).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, config["scheduler_kwargs"])
    )
    pipeline = Wan2_2_CameraPipeline(
        transformer=transformer,
        transformer_2=None,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
    )
    if offload:
        pipeline.enable_model_cpu_offload(device=device)
    else:
        pipeline.to(device)
    return pipeline, transformer_config.get("boundary", 0.875)


def camera_input(inference, camera):
    from utils.inference_utils import ActionToPoseFromID, GetPoseEmbedsFromPosesPrope

    frames = inference["num_frames"]
    poses = ActionToPoseFromID([camera["action"]], [camera["speed"]], duration=frames)[
        :frames
    ]
    camera, _ = GetPoseEmbedsFromPosesPrope(
        poses, inference["height"], inference["width"], len(poses)
    )
    return camera


def main(*, device="cuda", offload=True):
    requests = read_requests(__doc__, image_conditioned=True)
    import torch

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipeline, boundary = load_pipeline(config, device=device, offload=offload)
    camera = camera_input(config["inference"], config["camera"])
    for request in requests:
        with torch.no_grad():
            video = pipeline(
                request["prompt"],
                start_image=str(request["image"]),
                control_camera_video=camera,
                generator=torch.Generator(device="cpu").manual_seed(request["seed"]),
                boundary=boundary,
                **config["inference"],
            ).videos
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_rounded_video(
            video[0].permute(1, 2, 3, 0).numpy(), output, fps=config["fps"]
        )


if __name__ == "__main__":
    main()
