"""Generate images with StepFun's NextStep-1-Large pipeline."""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    sys.path.insert(0, str(checkpoint))
    from models.gen_pipeline import NextStepPipeline
    from models.nextstep_model import NextStep

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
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
    return NextStepPipeline(
        tokenizer=tokenizer, model=model, vae_name_or_path=str(checkpoint / "vae")
    ).to(device="cuda:0", dtype=torch.bfloat16)


@torch.inference_mode()
def generate_image(pipe, prompt, *, seed, hw, **sampling):
    return pipe.generate_image(prompt, seed=seed, hw=tuple(hw), **sampling)[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
