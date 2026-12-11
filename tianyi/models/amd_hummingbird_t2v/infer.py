"""Generate a video with AMD Hummingbird's merged 0.9B checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from torchvision.io import write_video

CONFIG = Path(__file__).with_name("config.json")
ARCHITECTURE = Path(
    "/opt/tianyi/hummingbird/t2v/configs/inference_t2v_512_v2.0_distil_09B.yaml"
)
FPS = 8
FRAMES = 26


def load_model(revision, device):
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


def save_video(pipeline, prompt, seed, output, device):
    from pytorch_lightning import seed_everything

    seed_everything(seed)
    getattr(torch, device.type).manual_seed_all(seed)
    with torch.autocast(device.type, dtype=torch.float16):
        video = pipeline(
            prompt=prompt,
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
    write_video(str(output), frames, fps=FPS, video_codec="h264", options={"crf": "10"})


def main(device="cuda:0", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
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
    device = torch.device(device)
    torch.set_num_threads(8)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    pipeline = load_model(json.loads(CONFIG.read_text())["revision"], device)
    for request in requests:
        save_video(
            pipeline,
            request["prompt"],
            request["seed"],
            Path(request["output"]),
            device,
        )


if __name__ == "__main__":
    main()
