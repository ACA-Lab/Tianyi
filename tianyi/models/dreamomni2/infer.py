"""Run DreamOmni2's instruction rewriting and diffusion editing stages."""

import argparse
import json
from pathlib import Path

import torch
from diffusers.utils import load_image
from dreamomni2.pipeline_dreamomni2 import DreamOmni2Pipeline
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from utils.vprocess import process_vision_info, resizeinput


def load_models(config, vlm_device_map="cuda"):
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "text_encoder_2/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "transformer/*",
            "vae/*",
        ],
    )
    root = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "vlm-model/*",
                "edit_lora/pytorch_lora_weights.safetensors",
            ],
        )
    )
    pipe = DreamOmni2Pipeline.from_pretrained(base, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.load_lora_weights(
        str(root / "edit_lora"),
        adapter_name="edit",
        weight_name="pytorch_lora_weights.safetensors",
    )
    pipe.set_adapters(["edit"], adapter_weights=[1])
    vlm_path = root / "vlm-model"
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vlm_path, dtype=torch.bfloat16, device_map=vlm_device_map
    )
    return pipe, vlm, AutoProcessor.from_pretrained(vlm_path)


def rewrite_instruction(vlm, processor, image_paths, instruction):
    content = [{"type": "image", "image": path} for path in image_paths]
    content.append({"type": "text", "text": instruction + " It is editing task."})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images, videos = process_vision_info(messages)
    inputs = processor(
        text=[text], images=images, videos=videos, padding=True, return_tensors="pt"
    ).to(vlm.device)
    generated_ids = vlm.generate(**inputs, do_sample=False, max_new_tokens=4096)
    decoded = processor.batch_decode(
        generated_ids[:, inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    # Strip the response markers used by the author CLI.
    return decoded[6:-7]


def main(
    *,
    device="cuda",
    vlm_device_map="cuda",
    move_vlm=Qwen2_5_VLForConditionalGeneration.to,
):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--image", nargs="+", help="Source image, followed by references"
    )
    source.add_argument("--requests", type=Path, help="ImgEdit JSONL requests")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/dreamomni2.png"))
    args = parser.parse_args()
    if args.image and not args.prompt:
        parser.error("--image requires --prompt")
    if args.requests:
        with args.requests.open() as file:
            requests = [
                {**row, "images": [row["image"]]} for row in map(json.loads, file)
            ]
    else:
        requests = [
            {
                "images": args.image,
                "prompt": args.prompt,
                "seed": args.seed,
                "output": args.output,
            }
        ]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe, vlm, processor = load_models(config, vlm_device_map)

    for request in requests:
        paths = request["images"]
        images = [resizeinput(load_image(path)) for path in paths]
        move_vlm(vlm, device)
        prompt = rewrite_instruction(vlm, processor, paths, request["prompt"])
        move_vlm(vlm, "cpu")
        torch.get_device_module(device).empty_cache()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        pipe(
            images=images,
            height=images[0].height,
            width=images[0].width,
            prompt=prompt,
            generator=torch.Generator(device=device).manual_seed(request["seed"]),
            **config["sampling"],
        ).images[0].save(output)


if __name__ == "__main__":
    main()
