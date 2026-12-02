"""Load Boogu's native BF16 components and place them using model CPU offload."""

from pathlib import Path

import torch
from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel
from boogu.schedulers.scheduling_flow_match_euler_discrete_time_shifting import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor


def load_pipeline(config, *, pipeline_class, prompt_list):
    torch.set_num_threads(8)
    root = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    weights = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    pipe = pipeline_class(
        transformer=BooguImageTransformer2DModel.from_pretrained(
            root / "transformer", **weights
        ),
        mllm=Qwen3VLForConditionalGeneration.from_pretrained(root / "mllm", **weights),
        vae=AutoencoderKL.from_pretrained(root / "vae", **weights),
        processor=Qwen3VLProcessor.from_pretrained(
            root / "processor", local_files_only=True
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            root / "scheduler", local_files_only=True
        ),
    )
    pipe.enable_model_cpu_offload_flag = True
    pipe.enable_model_cpu_offload(device="cuda:0")

    def generate(prompt, *, generator, **sampling):
        instruction = [prompt] if prompt_list else prompt
        return pipe(
            instruction=instruction, generator=generator, device="cuda:0", **sampling
        )

    return generate
