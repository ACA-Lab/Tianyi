"""Generate class-conditioned images from JiT-H/32."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, FlowMatchHeunDiscreteScheduler
from huggingface_hub import snapshot_download


@torch.inference_mode()
def main(*, device="cuda", prepare_pipeline=None):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--class-label", default=sampling["class_labels"])
    args = parser.parse_args()

    source = config["model"]
    subfolder = source["subfolder"]
    snapshot = snapshot_download(
        source["repo_id"], revision=source["revision"], allow_patterns=f"{subfolder}/*"
    )
    folder = Path(snapshot) / subfolder
    pipe = DiffusionPipeline.from_pretrained(
        str(folder),
        custom_pipeline=str(folder / "pipeline.py"),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    pipe.scheduler = FlowMatchHeunDiscreteScheduler.from_config(
        pipe.scheduler.config, shift=config["scheduler_shift"]
    )
    pipe.to(device)
    if prepare_pipeline is not None:
        prepare_pipeline(pipe)
    sampling["class_labels"] = args.class_label
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        generator = torch.Generator(device=device).manual_seed(args.seed + index)
        image = pipe(**sampling, generator=generator).images[0]
        image.convert("RGB").save(args.output_dir / f"{index:04d}.png")


if __name__ == "__main__":
    main()
