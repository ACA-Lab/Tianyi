"""Generate video with OnlyFlow's AnimateDiff v3 pipeline."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import DDIMScheduler, MotionAdapter, StableDiffusionPipeline
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from onlyflow.models.flow_adaptor import FlowEncoder
from onlyflow.models.unet import UNetMotionModel
from onlyflow.pipelines.pipeline_animation import FlowCtrlPipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.onlyflow.flow import (
    FRAMES,
    SIZE,
    extract_flow,
    load_raft,
    read_source,
)

CHANNELS = [320, 640, 1280, 1280]


def load_pipeline(device="cuda", *, offload=True):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = download_files(**config["base"])
    adapter = snapshot_download(
        "guoyww/animatediff-motion-adapter-v1-5-3",
        revision="2e8139b1d1269fd8a21deb96ad19455e187692eb",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    ip = snapshot_download(
        "h94/IP-Adapter",
        revision="018e402774aeeddd60609b4ecdb7e298259dc729",
        allow_patterns=[
            "models/ip-adapter_sd15.bin",
            "models/image_encoder/config.json",
            "models/image_encoder/model.safetensors",
        ],
    )
    checkpoint = hf_hub_download(
        "obvious-research/onlyflow",
        "weights_fp16.ckpt",
        revision="292491ad8856f9c604460096317499cea4f5615d",
    )
    scheduler = DDIMScheduler.from_pretrained(
        source / "scheduler",
        clip_sample=False,
        timestep_spacing="linspace",
        beta_schedule="linear",
        steps_offset=1,
        local_files_only=True,
    )
    base = StableDiffusionPipeline.from_pretrained(
        source,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
    )
    base.load_ip_adapter(
        ip,
        subfolder="models",
        weight_name="ip-adapter_sd15.bin",
        image_encoder_folder="image_encoder",
        local_files_only=True,
    )
    base.set_ip_adapter_scale(0.5)
    motion = MotionAdapter.from_pretrained(
        adapter,
        use_safetensors=True,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    unet = UNetMotionModel.from_unet2d(base.unet, motion_adapter=motion)
    unet.set_all_attn(
        flow_channels=CHANNELS,
        add_spatial=False,
        add_temporal=True,
        encoder_only=False,
        query_condition=True,
        key_value_condition=True,
        flow_scale=1.0,
    )
    encoder = FlowEncoder(
        downscale_factor=8,
        channels=CHANNELS,
        nums_rb=2,
        ksize=1,
        sk=True,
        use_conv=False,
        compression_factor=1,
        temporal_attention_nhead=8,
        positional_embeddings="sinusoidal",
        num_positional_embeddings=16,
        checkpointing=False,
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict(weights["flow_encoder_state_dict"])
    unet.load_state_dict(weights["attention_processor_state_dict"], strict=False)
    encoder.eval().requires_grad_(False)
    unet.eval().requires_grad_(False)
    pipe = FlowCtrlPipeline(
        vae=base.vae,
        text_encoder=base.text_encoder,
        tokenizer=base.tokenizer,
        unet=unet,
        motion_adapter=motion,
        flow_encoder=encoder,
        image_encoder=base.image_encoder,
        feature_extractor=base.feature_extractor,
        scheduler=scheduler,
    )
    torch.backends.cuda.enable_cudnn_sdp(False)
    if offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    pipe.enable_free_noise(context_length=16, context_stride=12)
    pipe.enable_free_noise_split_inference(
        temporal_split_size=16, spatial_split_size=256
    )
    pipe.unet.enable_forward_chunking(16)
    return pipe


@torch.inference_mode()
def generate(pipe, raft, request, device="cuda"):
    reference, video = read_source(request["video"])
    flow = extract_flow(raft.to(device), video)
    raft.cpu()
    torch.get_device_module(device).empty_cache()
    render(pipe, reference, flow, request)


@torch.inference_mode()
def render(pipe, reference, flow, request):
    frames = pipe(
        prompt=request["prompt"],
        negative_prompt="bad quality, worst quality",
        optical_flow=flow,
        width=SIZE,
        height=SIZE,
        num_frames=FRAMES,
        guidance_scale=7.5,
        num_inference_steps=30,
        val_scale_factor_temporal=0.75,
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        ip_adapter_image=reference,
        output_type="pil",
        motion_cross_attention_kwargs={"attn_scale": 1.0, "attn_scale_flow": 1.0},
    ).frames[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output), fps=8)
    if "frame_dir" in request:
        directory = Path(request["frame_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(frames):
            frame.save(directory / f"{index:04d}.png")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    pipe = load_pipeline(device)
    raft = load_raft()
    for line in args.requests.read_text().splitlines():
        generate(pipe, raft, json.loads(line), device)


if __name__ == "__main__":
    main()
