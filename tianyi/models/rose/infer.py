import argparse
from pathlib import Path

import torch
from accelerate.utils import set_seed
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from rose.models import (
    AutoencoderKLWan,
    CLIPModel,
    WanT5EncoderModel,
    WanTransformer3DModel,
)
from rose.pipeline import WanFunInpaintPipeline
from rose.utils.utils import get_video_and_mask, save_videos_grid
from transformers import AutoTokenizer

CONFIG = Path("/opt/tianyi/rose/configs/wan2.1/wan_civitai.yaml")


def load_pipeline(device="cuda"):
    base = Path(
        snapshot_download(
            "alibaba-pai/Wan2.1-Fun-1.3B-InP",
            revision="9bcbbcf673c0e6a996df6f3f25bee596ffa36d47",
            allow_patterns=["*.pth", "google/umt5-xxl/*"],
        )
    )
    removal = snapshot_download(
        "Kunbyte/ROSE",
        revision="8a5e57c9f25e73a4b62d324719cdf3367c13df59",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    config = OmegaConf.to_container(OmegaConf.load(CONFIG))
    text = config["text_encoder_kwargs"]
    vae = config["vae_kwargs"]
    scheduler = config["scheduler_kwargs"]
    scheduler.pop("scheduler_subpath")
    return WanFunInpaintPipeline(
        vae=AutoencoderKLWan.from_pretrained(
            str(base / vae["vae_subpath"]), additional_kwargs=vae
        ),
        text_encoder=WanT5EncoderModel.from_pretrained(
            str(base / text["text_encoder_subpath"]),
            additional_kwargs=text,
            low_cpu_mem_usage=True,
        ),
        tokenizer=AutoTokenizer.from_pretrained(base / text["tokenizer_subpath"]),
        transformer=WanTransformer3DModel.from_pretrained(
            removal,
            transformer_additional_kwargs=config["transformer_additional_kwargs"],
        ),
        scheduler=FlowMatchEulerDiscreteScheduler(**scheduler),
        clip_image_encoder=CLIPModel.from_pretrained(
            str(base / config["image_encoder_kwargs"]["image_encoder_subpath"])
        ),
    ).to(device, torch.float16)


@torch.no_grad()
def generate(pipeline, video, mask, output, prompt="", seed=42, frame_count=17):
    set_seed(seed)
    input_video, input_mask, _, _ = get_video_and_mask(
        input_video_path=str(video),
        input_mask_path=str(mask),
        video_length=frame_count,
        sample_size=(480, 720),
    )
    result = pipeline(
        prompt=prompt,
        video=input_video,
        mask_video=input_mask,
        num_frames=frame_count,
        num_inference_steps=50,
    ).videos
    output.parent.mkdir(parents=True, exist_ok=True)
    save_videos_grid(result, str(output), fps=15)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(
        description="Remove the masked region from a video with ROSE."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--frames", type=int, default=17, help="Number of input frames (16n + 1)."
    )
    args = parser.parse_args()
    generate(
        load_pipeline(device),
        args.video,
        args.mask,
        args.output,
        args.prompt,
        args.seed,
        args.frames,
    )


if __name__ == "__main__":
    main()
