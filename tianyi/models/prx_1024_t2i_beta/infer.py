"""Generate images with Photoroom PRX 1024 T2I Beta."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    PRXPipeline,
    PRXTransformer2DModel,
)
from huggingface_hub import snapshot_download
from transformers import GemmaTokenizerFast
from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoder

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(8)
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    pipe = PRXPipeline(
        transformer=PRXTransformer2DModel.from_pretrained(
            snapshot / "transformer", **options
        ),
        text_encoder=T5GemmaEncoder.from_pretrained(
            snapshot / "text_encoder", **options
        ),
        vae=AutoencoderKL.from_pretrained(snapshot / "vae", **options),
        tokenizer=GemmaTokenizerFast.from_pretrained(
            snapshot / "tokenizer", local_files_only=True
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            snapshot / "scheduler", local_files_only=True
        ),
        default_sample_size=config["default_sample_size"],
    )
    return pipe.to(device=device, dtype=torch.bfloat16)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
