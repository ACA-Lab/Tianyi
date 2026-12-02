"""Map the LAION ViT-H/14 text tower to Transformers' CLIP layout."""

import torch
from huggingface_hub import hf_hub_download
from transformers import CLIPTextConfig, CLIPTextModelWithProjection


def convert_text_weights(original, num_layers):
    weights = {
        "text_model.embeddings.token_embedding.weight": original[
            "token_embedding.weight"
        ],
        "text_model.embeddings.position_embedding.weight": original[
            "positional_embedding"
        ],
        "text_projection.weight": original["text_projection"].T,
        "text_model.final_layer_norm.weight": original["ln_final.weight"],
        "text_model.final_layer_norm.bias": original["ln_final.bias"],
    }
    parts = {
        "attn.out_proj": "self_attn.out_proj",
        "ln_1": "layer_norm1",
        "ln_2": "layer_norm2",
        "mlp.c_fc": "mlp.fc1",
        "mlp.c_proj": "mlp.fc2",
    }
    for layer in range(num_layers):
        source = f"transformer.resblocks.{layer}"
        target = f"text_model.encoder.layers.{layer}"
        for suffix in ("weight", "bias"):
            qkv = original[f"{source}.attn.in_proj_{suffix}"].chunk(3, dim=0)
            for name, value in zip(("q", "k", "v"), qkv):
                weights[f"{target}.self_attn.{name}_proj.{suffix}"] = value
            for old, new in parts.items():
                weights[f"{target}.{new}.{suffix}"] = original[
                    f"{source}.{old}.{suffix}"
                ]
    return weights


def load_text_encoder(config):
    source = config["openclip"]
    filename = hf_hub_download(**source, filename=config["openclip_weight"])
    original = torch.load(filename, map_location="cpu", weights_only=True)
    text_config = CLIPTextConfig.from_pretrained(
        source["repo_id"], revision=source["revision"]
    )
    weights = convert_text_weights(original, text_config.num_hidden_layers)
    return CLIPTextModelWithProjection.from_pretrained(
        None, config=text_config, state_dict=weights, torch_dtype=torch.float16
    )
