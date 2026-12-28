"""Generate a video with AMD Hummingbird's merged 0.9B checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

CONFIG = Path(__file__).with_name("config.json")
ARCHITECTURE = Path(
    "/opt/tianyi/hummingbird/t2v/configs/inference_t2v_512_v2.0_distil_09B.yaml"
)
FPS = 8
FRAMES = 26


def load_model(revision, device="cuda:0"):
    device = torch.device(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True

    for module in ("deepspeed", "xformers", "flash_attn", "transformer_engine"):
        sys.modules[module] = None

    from pipeline.t2v_turbo_vc2_pipeline import T2VTurboVC2Pipeline
    from scheduler.t2v_turbo_scheduler import T2VTurboScheduler

    checkpoint = hf_hub_download(
        "amd/AMD-Hummingbird-T2V",
        filename="09B_merged_all_noflash.pt",
        revision=revision,
    )
    config = OmegaConf.load(ARCHITECTURE).model
    # The pinned author checkpoint stores the complete LatentDiffusion module.
    model = torch.load(checkpoint, map_location="cpu", weights_only=False).eval()
    scheduler = T2VTurboScheduler(
        linear_start=config.params.linear_start, linear_end=config.params.linear_end
    )
    return T2VTurboVC2Pipeline(model, scheduler, config).to(
        device=device, dtype=torch.float16
    )


def write_video(filename, frames, **options):
    from torchvision import io

    io.write_video(filename, frames, **options)


def save_video(pipeline, prompt, seed, output, *, draw=None, writer=None):
    from pytorch_lightning import seed_everything

    device = pipeline._execution_device
    seed_everything(seed)
    getattr(torch, device.type).manual_seed_all(seed)
    with torch.autocast(device.type, dtype=torch.float16):
        video = pipeline(
            prompt=prompt,
            latents=draw(seed) if draw else None,
            frames=FRAMES,
            fps=FPS,
            guidance_scale=7.5,
            num_inference_steps=8,
            num_videos_per_prompt=1,
        )[0]
    # Match the upstream RGB quantization and H.264 encoder settings.
    frames = video.detach().cpu().float().clamp(-1.0, 1.0).permute(1, 0, 2, 3)
    frames = (((frames + 1.0) / 2.0) * 255).to(torch.uint8).permute(0, 2, 3, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    encode = writer or write_video
    encode(str(output), frames, fps=FPS, video_codec="h264", options={"crf": "10"})


def main(*, loader=None, draw=None, writer=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prompt is not None and args.output is None:
        parser.error("--prompt requires --output")

    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]
    )
    torch.set_num_threads(8)
    load = loader or load_model
    pipeline = load(json.loads(CONFIG.read_text())["revision"])
    for request in requests:
        save_video(
            pipeline,
            request["prompt"],
            request["seed"],
            Path(request["output"]),
            draw=draw,
            writer=writer,
        )


if __name__ == "__main__":
    main()
