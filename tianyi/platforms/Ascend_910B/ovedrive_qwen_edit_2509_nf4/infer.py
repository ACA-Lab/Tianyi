from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedEditPipeline,
    edit_noise,
    run_staged,
)

from .weights import load_component


def load_pipeline(config):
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
    return StagedEditPipeline.from_pretrained(
        root,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        vae=load_component(root / "vae"),
        text_encoder=load_component(root / "text_encoder"),
        transformer=load_component(root / "transformer"),
    )


if __name__ == "__main__":
    with edit_noise():
        run_staged("ovedrive_qwen_edit_2509_nf4", load_pipeline, edit_rgb)
