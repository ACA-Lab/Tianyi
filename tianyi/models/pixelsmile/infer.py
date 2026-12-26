"""Edit a portrait's expression with PixelSmile."""

import argparse
import json
from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file


class PixelSmilePipeline(QwenImageEditPlusPipeline):
    def encode_prompt(self, *args, **kwargs):
        embeddings, mask = super().encode_prompt(*args, **kwargs)
        # Linear conditioning keeps the mask even when every token is active.
        if mask is None:
            mask = torch.ones(
                embeddings.shape[:2], dtype=torch.long, device=embeddings.device
            )
        return embeddings, mask


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--expression")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return [json.loads(line) for line in args.requests.read_text().splitlines()]
    if args.expression is None or args.output is None:
        parser.error("--image requires --expression and --output")
    return [vars(args)]


def load_pipeline(config, device="cuda:0", *, cpu_offload=False):
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "processor/*",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    adapter = load_file(hf_hub_download(**config["lora"]))
    adapter = {
        key.replace(".lora.down.weight", ".lora_A.weight").replace(
            ".lora.up.weight", ".lora_B.weight"
        ): tensor
        for key, tensor in adapter.items()
    }
    transformer = QwenImageTransformer2DModel.from_pretrained(
        base,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    pipe = PixelSmilePipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipe.load_lora_weights(adapter, adapter_name="pixelsmile", low_cpu_mem_usage=False)
    pipe.set_adapters("pixelsmile", 1.0)
    if cpu_offload:
        pipe.enable_model_cpu_offload(gpu_id=0, device="cuda")
        return pipe

    device_map = infer_auto_device_map(
        transformer,
        max_memory={0: "18GiB", 1: "24GiB"},
        dtype=torch.bfloat16,
        no_split_module_classes=transformer._no_split_modules,
    )
    pipe.transformer = dispatch_model(transformer, device_map=device_map, main_device=0)
    pipe.text_encoder.to(device)
    pipe.vae.to(device)
    return pipe


def main(device="cuda:0", *, cpu_offload=False):
    from infer import load_input_image, run_edit

    requests = read_requests()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, device, cpu_offload=cpu_offload)
    for request in requests:
        image = load_input_image(request["image"])
        result = run_edit(
            pipe,
            image,
            request["expression"],
            request["scale"],
            "person",
            request["seed"],
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        result.save(output)


if __name__ == "__main__":
    main()
