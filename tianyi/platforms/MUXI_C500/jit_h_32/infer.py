"""Generate class-conditioned images with JiT-H/32 on MetaX C500."""

import argparse
import json
import sys
from pathlib import Path

import torch
from diffusers import FlowMatchHeunDiscreteScheduler
from huggingface_hub import snapshot_download

from tianyi.models.jit_h_32 import infer


def load_pipeline(source):
    subfolder = source["subfolder"]
    snapshot = snapshot_download(
        source["repo_id"], revision=source["revision"], allow_patterns=f"{subfolder}/*"
    )
    folder = Path(snapshot) / subfolder
    # Diffusers 0.35 cannot infer the custom pipeline's id2label argument.
    sys.path[:0] = [str(folder), str(folder / "transformer")]
    from jit_transformer_2d import JiTTransformer2DModel
    from pipeline import JiTPipeline

    return JiTPipeline(
        transformer=JiTTransformer2DModel.from_pretrained(
            folder / "transformer", torch_dtype=torch.float32
        ),
        scheduler=FlowMatchHeunDiscreteScheduler.from_pretrained(folder / "scheduler"),
        id2label=json.loads((folder / "model_index.json").read_text())["id2label"],
    )


@torch.inference_mode()
def main():
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--class-label", default=sampling["class_labels"])
    args = parser.parse_args()

    pipe = load_pipeline(config["model"])
    pipe.scheduler = FlowMatchHeunDiscreteScheduler.from_config(
        pipe.scheduler.config, shift=config["scheduler_shift"]
    )
    pipe.to("cuda")
    sampling["class_labels"] = args.class_label
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        generator = torch.Generator(device="cuda").manual_seed(args.seed + index)
        image = pipe(**sampling, generator=generator).images[0]
        image.convert("RGB").save(args.output_dir / f"{index:04d}.png")


if __name__ == "__main__":
    main()
