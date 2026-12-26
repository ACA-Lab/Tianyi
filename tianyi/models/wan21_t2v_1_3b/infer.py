"""Expand a prompt with Qwen and generate a video with Wan2.1."""

import json
from pathlib import Path

import torch
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_text_to_video import load_pipeline


def expand_prompt(
    model, tokenizer, system_prompt, prompt, seed, *, device="cuda:0", offload=True
):
    device = torch.device(device)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model.to(device)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    accelerator = torch.get_device_module(device)
    with torch.random.fork_rng(devices=[device.index], device_type=device.type):
        torch.random.default_generator.manual_seed(seed)
        accelerator.default_generators[device.index].manual_seed(seed)
        tokens = model.generate(**inputs, max_new_tokens=512)
    if offload:
        model.to("cpu")
    completion = tokens[:, inputs.input_ids.shape[1] :]
    return tokenizer.batch_decode(completion, skip_special_tokens=True)[0]


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    root = Path(__file__).parent
    config = json.loads((root / "config.json").read_text())
    system_prompt = (root / "system_prompt.txt").read_text().removesuffix("\n")
    checkpoint = snapshot_download(**config["prompt_expander"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype="auto",
        attn_implementation="flash_attention_2",
        device_map="cpu",
    )
    pipe = load_pipeline(config)
    pipe.enable_model_cpu_offload()
    for row in requests:
        prompt = expand_prompt(
            model, tokenizer, system_prompt, row["prompt"], row["seed"]
        )
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        frames = pipe(prompt=prompt, generator=generator, **config["sampling"]).frames[
            0
        ]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
