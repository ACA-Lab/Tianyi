"""Text conditioning for the empty Open-H instruction."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel


def encode_instruction():
    source = Path(
        snapshot_download(
            "nvidia/Cosmos-Reason1-7B",
            revision="3210bec0495fdc7a8d3dbb8d58da5711eab4b423",
            allow_patterns=["*.json", "model-*.safetensors"],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(source)
    template = json.loads((source / "chat_template.json").read_text())
    system = (
        "You are a helpful assistant who will provide prompts to an image generator."
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": ""}]},
    ]
    ids = tokenizer.apply_chat_template(
        messages,
        chat_template=template["chat_template"],
        tokenize=True,
        add_generation_prompt=False,
        add_vision_id=False,
    )
    ids.extend([tokenizer.pad_token_id] * (512 - len(ids)))

    # Open-H uses all 512 positions, including the padding, for cross-attention.
    model = Qwen2_5_VLModel.from_pretrained(
        source, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    output = model(
        torch.tensor([ids]),
        position_ids=torch.arange(512).view(1, 1, -1).expand(3, 1, -1),
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    layers = [
        (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-8)
        for x in output.hidden_states[1:]
    ]
    return torch.cat(layers, dim=-1)
