"""Answer a question about one image with Qwen2.5-VL-7B-Instruct-AWQ."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed


def checkpoint():
    return snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )


def load(directory, device):
    processor = AutoProcessor.from_pretrained(directory, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        directory,
        torch_dtype=torch.float16,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    return processor, model.eval()


@torch.inference_mode()
def answer(processor, model, image, question, seed):
    set_seed(seed)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[prompt], images=[image], padding=True, return_tensors="pt"
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    continuation = output[:, inputs.input_ids.shape[1] :]
    return processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()


def main(load_model=load):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    processor, model = load_model(checkpoint(), "cuda:0")
    with Image.open(args.image) as image:
        print(answer(processor, model, image.convert("RGB"), args.prompt, args.seed))


if __name__ == "__main__":
    main()
