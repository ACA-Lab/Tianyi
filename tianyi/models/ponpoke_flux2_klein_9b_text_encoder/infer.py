"""Run FLUX.2-klein-9B with the Ponpoke Qwen3 text encoder."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3ForCausalLM

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda", sequential=True):
    if sequential:
        getattr(torch, device).set_per_process_memory_fraction(0.22, 0)
    source = snapshot_download(**config["text_encoder"])
    encoder = Qwen3ForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    pipe = Flux2KleinPipeline.from_pretrained(
        download_files(**config["base"]),
        text_encoder=encoder,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    if not sequential:
        return pipe.to(device)
    pipe.enable_sequential_cpu_offload(gpu_id=0, device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
