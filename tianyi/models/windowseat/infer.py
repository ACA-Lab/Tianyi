"""Remove reflections with the original WindowSeat short-edge tiled inference."""

import argparse
import json
from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel
from huggingface_hub import snapshot_download
from peft import LoraConfig
from safetensors.torch import load_file
from windowseat_inference import run_inference

CONFIG = Path(__file__).with_name("config.json")


def load_network(config, accelerator="cuda"):
    base = snapshot_download(
        **config["base"], allow_patterns=["vae/*", "transformer/*"]
    )
    model = Path(
        snapshot_download(
            **config["adapter"],
            allow_patterns=[
                "model_index.json",
                "text_embeddings/*",
                "transformer_lora/*",
            ],
        )
    )
    vae = AutoencoderKLQwenImage.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.bfloat16
    )
    transformer = QwenImageTransformer2DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=torch.bfloat16
    )

    weights = load_file(
        str(model / "transformer_lora/pytorch_lora_weights.safetensors")
    )
    adapter = LoraConfig.from_pretrained(model, subfolder="transformer_lora")
    adapter.target_modules = {name.split(".lora_")[0] for name in weights}
    transformer.add_adapter(adapter)
    _, unexpected = transformer.load_state_dict(weights, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected WindowSeat LoRA tensors: {unexpected}")
    del weights

    mapping = infer_auto_device_map(
        transformer,
        max_memory=dict(enumerate(config["max_memory"])),
        dtype=torch.bfloat16,
        no_split_module_classes=transformer._no_split_modules,
    )
    devices = (0, 1, f"{accelerator}:0", f"{accelerator}:1")
    if any(device not in devices for device in mapping.values()):
        raise RuntimeError(
            f"WindowSeat requires two accelerator devices for its BF16 transformer: {mapping}"
        )
    transformer = dispatch_model(transformer, device_map=mapping, main_device=0)
    vae.to(f"{accelerator}:0")
    embeds = load_file(str(model / "text_embeddings/state_dict.safetensors"))
    resolution = json.loads((model / "model_index.json").read_text())[
        "processing_resolution"
    ]
    return vae, transformer, embeds, resolution


def main(accelerator="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", type=Path, help="Folder containing reflection images"
    )
    source.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/outputs/windowseat"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"input": args.input, "output": args.output}]
    )
    backend = getattr(torch, accelerator)
    if backend.device_count() != 2:
        raise RuntimeError(f"WindowSeat requires two visible {accelerator} devices")
    torch.set_num_threads(8)
    network = load_network(config, accelerator)
    torch.manual_seed(args.seed)
    backend.manual_seed_all(args.seed)
    with torch.inference_mode(mode=accelerator == "mlu"):
        for request in requests:
            run_inference(
                *network,
                str(request["input"]),
                str(request["output"]),
                save_comparison=False,
                save_alternating=False,
                batch_size=config["batch_size"],
                num_workers=config["num_workers"],
            )


if __name__ == "__main__":
    main()
