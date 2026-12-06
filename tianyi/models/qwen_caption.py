"""Load Qwen vision-language models for the recorded single-image caption task."""

import torch
from transformers import AutoProcessor


def load_captioner(model_type, config):
    repo = config["repo_id"]
    revision = config["revision"]
    model = model_type.from_pretrained(
        repo,
        revision=revision,
        torch_dtype=getattr(torch, config["dtype"]),
        **config["model_kwargs"],
    ).eval()
    processor = AutoProcessor.from_pretrained(repo, revision=revision, use_fast=False)
    return make_captioner(model, processor, device="cuda")


def make_captioner(model, processor, *, device, **decode_options):
    def caption(image, path, prompt):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": path.as_uri()},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        ).to(device)
        ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        return processor.batch_decode(
            ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            **decode_options,
        )[0]

    return caption
