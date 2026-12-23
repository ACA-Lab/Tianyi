"""Generate a video from a pose track and text prompt with Follow-Your-Pose."""

import argparse
from pathlib import Path

import torch
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDIMScheduler
from followyourpose.models.unet import UNet3DConditionModel
from followyourpose.pipelines.pipeline_followyourpose import FollowYourPosePipeline
from followyourpose.util import save_videos_grid
from huggingface_hub import snapshot_download
from transformers import CLIPTextModel, CLIPTokenizer


def load_pipeline(device="cuda", prepare=None):
    checkpoint = Path(
        snapshot_download(
            "YueMafighting/FollowYourPose_v1",
            revision="985a37e3a30eef69c3ed9be6eaef3b906f52003f",
            allow_patterns=[
                "followyourpose_checkpoint-1000/pytorch_model.bin",
                "pose_encoder.pth",
                "stable-diffusion-v1-4/scheduler/*",
                "stable-diffusion-v1-4/tokenizer/*",
                "stable-diffusion-v1-4/text_encoder/*",
                "stable-diffusion-v1-4/unet/*",
                "stable-diffusion-v1-4/vae/*",
            ],
        )
    )
    base = str(checkpoint / "stable-diffusion-v1-4")
    unet = UNet3DConditionModel.from_pretrained_2d(
        base, subfolder="unet", pose_encoder_path=str(checkpoint / "pose_encoder.pth")
    )
    unet.load_state_dict(
        torch.load(
            checkpoint / "followyourpose_checkpoint-1000/pytorch_model.bin",
            map_location="cpu",
        )
    )
    if prepare is None:
        unet.enable_xformers_memory_efficient_attention()
    pipe = FollowYourPosePipeline(
        vae=AutoencoderKL.from_pretrained(base, subfolder="vae"),
        text_encoder=CLIPTextModel.from_pretrained(base, subfolder="text_encoder"),
        tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
        unet=unet.eval(),
        scheduler=DDIMScheduler.from_pretrained(base, subfolder="scheduler"),
    )
    pipe.enable_vae_slicing()
    if prepare is not None:
        prepare(pipe)
    return pipe.to(device)


def main(device="cuda", prepare=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-video", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    set_seed(args.seed)
    pipe = load_pipeline(device, prepare)
    result = pipe(
        args.prompt,
        skeleton_path=str(args.pose_video),
        frame_skeleton_stride=5,
        video_length=32,
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=12.5,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    )
    save_videos_grid(result.videos, str(args.output.resolve()), fps=8)


if __name__ == "__main__":
    main()
