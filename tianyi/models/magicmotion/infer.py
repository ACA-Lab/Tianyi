"""Animate a reference image with a stage-2 MagicMotion trajectory map."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler
from diffusers.utils import export_to_video, load_image, load_video
from huggingface_hub import snapshot_download
from models.magicmotion_transformer_3d import MagicMotionTransformer3DModel
from models.trajectory_controlnet import TrajectoryControlnet
from pipelines.pipeline_magicmotion import MagicMotionPipeline
from transformers import T5EncoderModel, T5Tokenizer


def load_pipeline():
    base = snapshot_download(
        "zai-org/CogVideoX-5b-I2V",
        revision="a6f0f4858a8395e7429d82493864ce92bf73af11",
        allow_patterns=[
            "tokenizer/*",
            "text_encoder/*",
            "vae/*",
            "scheduler/*",
            "transformer/*",
        ],
    )
    stage = (
        Path(
            snapshot_download(
                "quanhaol/MagicMotion",
                revision="df55b8fe40f6948e8b690f07f0260b6a484b5ff6",
                allow_patterns=["stage2/box.pt", "stage2/box_perception_head.pt"],
            )
        )
        / "stage2"
    )
    tokenizer = T5Tokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(base, subfolder="text_encoder").cuda()
    vae = AutoencoderKLCogVideoX.from_pretrained(base, subfolder="vae").cuda()
    transformer = MagicMotionTransformer3DModel.from_pretrained(
        base,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        use_perception_head=True,
    )
    head = torch.load(
        stage / "box_perception_head.pt", map_location="cpu", weights_only=False
    )
    transformer.perception_head.load_state_dict(head["state_dict"])
    del head
    config = {
        key: value
        for key, value in transformer.config.items()
        if "use_perception_head" not in key
    }
    controlnet = TrajectoryControlnet(**config)
    control = torch.load(stage / "box.pt", map_location="cpu", weights_only=False)
    controlnet.load_state_dict(control["state_dict"])
    del control
    pipe = MagicMotionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        controlnet=controlnet,
        scheduler=CogVideoXDPMScheduler.from_pretrained(base, subfolder="scheduler"),
    ).to(torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


def generate(pipe, image, trajectory, prompt, seed, output):
    frames = pipe(
        image=load_image(image),
        prompt=prompt,
        guidance_scale=6.0,
        use_dynamic_cfg=False,
        height=480,
        width=720,
        max_sequence_length=pipe.transformer.config.max_text_seq_length,
        trajectory_maps=load_video(trajectory),
        controlnet_weights=1.0,
        num_frames=49,
        num_inference_steps=50,
        generator=torch.Generator().manual_seed(seed),
        output_type="np",
    ).frames[0]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output), fps=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--requests", type=Path)
    mode.add_argument("--image")
    parser.add_argument("--trajectory")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.requests:
        requests = [
            json.loads(line)
            for line in args.requests.read_text().splitlines()
            if line.strip()
        ]
    else:
        if args.trajectory is None or args.prompt is None or args.output is None:
            parser.error("--image requires --trajectory, --prompt and --output")
        requests = [
            dict(
                image=args.image,
                trajectory=args.trajectory,
                prompt=args.prompt,
                seed=args.seed,
                output=args.output,
            )
        ]
    pipe = load_pipeline()
    for request in requests:
        generate(pipe, **request)


if __name__ == "__main__":
    main()
