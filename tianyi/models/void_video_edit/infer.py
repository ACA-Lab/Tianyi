"""Run native Netflix VOID pass 1 on a video and its quadmask."""

import argparse
from pathlib import Path

import torch
from config.quadmask_cogvideox import get_config
from huggingface_hub import hf_hub_download, snapshot_download
from inference.cogvideox_fun.predict_v2v import load_pipeline, run_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing input_video.mp4, quadmask_0.mp4 and prompt.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-tensor",
        action="store_true",
        help="Keep raw video frames for pixel-level scoring.",
    )
    args = parser.parse_args()

    cfg = get_config()
    cfg.video_model.model_name = snapshot_download(
        "alibaba-pai/CogVideoX-Fun-V1.5-5b-InP",
        revision="85e5c23b6e864261d86dd9f26cd1cd96621d811e",
        allow_patterns=[
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    cfg.video_model.transformer_path = hf_hub_download(
        "netflix/void-model",
        "void_pass1.safetensors",
        revision="1a0ed95d55ff6a85b7501ce82cde21d3be695943",
    )
    cfg.system.gpu_memory_mode = "model_cpu_offload"
    cfg.system.seed = args.seed
    cfg.data.data_rootdir = str(args.input_dir.parent)
    cfg.experiment.save_path = str(args.output_dir)
    cfg.experiment.skip_if_exists = False
    pipe, vae, generator = load_pipeline(cfg)
    sample = run_inference(cfg, pipe, vae, generator, args.input_dir.name, [-1])
    if args.save_tensor:
        torch.save(sample.detach().cpu(), args.output_dir / "frames.pt")


if __name__ == "__main__":
    main()
