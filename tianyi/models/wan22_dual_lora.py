"""Load separate high- and low-noise LoRAs for Wan 2.2 inference."""

from pathlib import Path

import torch
from diffusers import UniPCMultistepScheduler, WanImageToVideoPipeline
from huggingface_hub import hf_hub_download, snapshot_download

CHECKPOINT = {
    "repo_id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    "revision": "596658fd9ca6b7b71d5057529bbf319ecbc61d74",
    "allow_patterns": [
        "model_index.json",
        "scheduler/*",
        "text_encoder/*",
        "tokenizer/*",
        "transformer/*",
        "transformer_2/*",
        "vae/*",
    ],
}


def load_pipeline(config, *, pipeline_cls=WanImageToVideoPipeline):
    torch.set_num_threads(4)
    base = snapshot_download(**config.get("checkpoint", CHECKPOINT))
    pipe = pipeline_cls.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=config["flow_shift"]
    )
    high = Path(hf_hub_download(**config["high_adapter"]))
    low = Path(hf_hub_download(**config["low_adapter"]))
    pipe.load_lora_weights(str(high.parent), weight_name=high.name, adapter_name="high")
    pipe.load_lora_weights(
        str(low.parent),
        weight_name=low.name,
        adapter_name="low",
        load_into_transformer_2=True,
    )
    pipe.transformer.set_adapters("high", 1.0)
    pipe.transformer_2.set_adapters("low", 1.0)
    return pipe
