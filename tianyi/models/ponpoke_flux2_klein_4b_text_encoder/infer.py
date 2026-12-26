"""Run FLUX.2-klein-4B with Ponpoke’s replacement Qwen3 encoder and tokenizer."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    source = Path(snapshot_download(**config["text_encoder"])) / config["subfolder"]
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        source, torch_dtype=torch.bfloat16, local_files_only=True
    ).eval()
    pipe = Flux2KleinPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        text_encoder=encoder.to(device),
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
