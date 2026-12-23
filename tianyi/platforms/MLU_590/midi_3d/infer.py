"""Generate a MIDI-3D scene from an image and an instance-label mask."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

CONFIG = Path(__file__).with_name("config.json")


def reconstruct(config, image, mask, output, seed):
    import sys

    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    set_precision()
    from midi.pipelines.pipeline_midi import MIDIPipeline

    from scripts.inference_midi import run_midi

    checkpoint = snapshot_download(**config["checkpoint"])
    model = MIDIPipeline.from_pretrained(checkpoint, local_files_only=True)
    model = model.to("mlu:0", torch.bfloat16)
    model.init_custom_adapter(
        set_self_attn_module_names=[f"blocks.{index}" for index in range(8, 13)]
    )
    scene = run_midi(
        model,
        str(image),
        str(mask),
        seed=seed,
        num_inference_steps=config["steps"],
        guidance_scale=config["guidance_scale"],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    reconstruct(config, args.image, args.mask, args.output, args.seed)


if __name__ == "__main__":
    main()
