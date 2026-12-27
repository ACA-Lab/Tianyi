"""Generate camera motion tags with the LAMP Qwen2.5-VL planner."""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

CONFIG = Path(__file__).with_name("config.json")
TAG_FIELDS = re.compile(
    r"t_x:\s*(\S+)\s+t_y:\s*(\S+)\s+t_z:\s*(\S+)\s+"
    r"yaw:\s*(\S+)\s+tilt:\s*(\S+)\s+roll:\s*(\S+)"
)


def load_model(*, device="cuda:0"):
    config = json.loads(CONFIG.read_text())
    checkpoint = config["checkpoint"].copy()
    model_id = checkpoint.pop("repo_id")
    processor = AutoProcessor.from_pretrained(model_id, **checkpoint)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map={"": device},
        low_cpu_mem_usage=True,
        **checkpoint,
    ).eval()
    return processor, model, config["generation"]


@torch.inference_mode()
def generate(model_bundle, prompt, seed):
    processor, model, generation = model_bundle
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], padding=True, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    tokens = model.generate(**inputs, **generation)[:, inputs.input_ids.shape[1] :]
    return processor.batch_decode(
        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def parse_tags(response):
    tags = []
    for line in response.splitlines():
        line = line.strip()
        if line.startswith("free-form"):
            line = line.removeprefix("free-form").strip()
            fields = TAG_FIELDS.findall(line)
            if fields:
                line = " ".join(value for segment in fields for value in segment)
        tags.extend(line.split())
    return tags


def main(*, load_model=load_model, generate=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    response = generate(load_model(), args.prompt, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "response.txt").write_text(response + "\n")
    (args.output_dir / "tags.txt").write_text(" ".join(parse_tags(response)) + "\n")


if __name__ == "__main__":
    main()
