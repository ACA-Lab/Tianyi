from functools import partial
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedEditPipeline,
    StagedOriginalPipeline,
    edit_noise,
    run_staged,
)

from .weights import load_component


def load_pipeline(config, *, pipeline):
    torch.set_num_threads(8)
    root = Path(
        snapshot_download(
            repo_id=config["repo_id"],
            revision=config["revision"],
            allow_patterns=[
                "model_index.json",
                "processor/*",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
            ],
        )
    )
    return pipeline.from_pretrained(
        root,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        vae=load_component(root / "vae"),
        text_encoder=load_component(root / "text_encoder"),
        transformer=load_component(root / "transformer"),
    )


def main(name, *, original=False):
    pipeline = StagedOriginalPipeline if original else StagedEditPipeline
    with edit_noise(original=original):
        run_staged(name, partial(load_pipeline, pipeline=pipeline), edit_rgb)
