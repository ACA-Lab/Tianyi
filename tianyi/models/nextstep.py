"""Load StepFun’s native NextStep pipeline and checkpoint."""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


def load_pipeline(
    config, *, device="cuda:0", source=None, vae_loader=None, **tokenizer_options
):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    sys.path.insert(0, str(source or checkpoint))
    from models.gen_pipeline import NextStepPipeline
    from models.nextstep_model import NextStep

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, **tokenizer_options
    )
    model, loading_info = NextStep.from_pretrained(
        checkpoint,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f"NextStep checkpoint load was incomplete: {loading_info}")
    vae = checkpoint / "vae"
    options = {"vae": vae_loader(vae)} if vae_loader else {"vae_name_or_path": str(vae)}
    return NextStepPipeline(tokenizer=tokenizer, model=model, **options).to(
        device=device, dtype=torch.bfloat16
    )
