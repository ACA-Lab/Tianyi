"""Generate an equirectangular panorama with HunyuanWorld-1 PanoDiT-Text."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from hy3dworld.models.pano_generator import Text2PanoramaPipelines

CONFIG = Path(__file__).with_name("config.json")


def generate(config, prompt, seed):
    base = snapshot_download(**config["base"])
    lora = Path(hf_hub_download(**config["lora"]))
    pipeline = Text2PanoramaPipelines.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.load_lora_weights(
        str(lora.parent), weight_name=lora.name, torch_dtype=torch.bfloat16
    )
    pipeline.fuse_lora()
    pipeline.unload_lora_weights()
    pipeline.enable_model_cpu_offload()
    pipeline.enable_vae_tiling()
    return pipeline(
        prompt,
        negative_prompt="",
        generator=torch.Generator("cpu").manual_seed(seed),
        **config["sampling"],
    ).images[0]


def main():
    config = json.loads(CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=config["prompt"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--output", type=Path, default=Path("/outputs/panorama.png"))
    args = parser.parse_args()

    image = generate(config, args.prompt, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
