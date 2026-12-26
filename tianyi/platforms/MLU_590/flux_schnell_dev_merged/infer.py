"""Generate images from FLUX.1 Schnell–Dev merged on MLU590."""

import json
from pathlib import Path

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from huggingface_hub import hf_hub_download
from transformers import CLIPTokenizer, T5EncoderModel, T5Tokenizer
from transformers.models.t5 import modeling_t5

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

MODELS = Path(__file__).resolve().parents[3] / "models"
CONFIG = MODELS / "flux_schnell_dev_merged/config.json"


class T5LayerNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


class MLUFluxPipeline(FluxPipeline):
    def encode_prompt(self, *args, **kwargs):
        values = super().encode_prompt(*args, **kwargs)
        dtype = self.transformer.dtype
        return tuple(
            value.to(dtype) if value.is_floating_point() else value for value in values
        )


def load_pipeline(config):
    torch.set_num_threads(8)
    set_precision()
    torch.backends.mlu.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.mlu.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.mlu.allow_fp16_bf16_reduction_math_sdp(False)
    torch.mlu.set_per_process_memory_fraction(0.75, 0)
    modeling_t5.T5LayerNorm = T5LayerNorm
    base = json.loads((MODELS / "lora_bases.json").read_text())["flux_1_dev"][
        "checkpoint"
    ]
    files = {
        name: digest
        for name, digest in base["files"].items()
        if not name.startswith("transformer/") or name == "transformer/config.json"
    }
    source = download_files(base["repo_id"], base["revision"], files)
    weights = hf_hub_download(**config["transformer"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    transformer = FluxTransformer2DModel.from_single_file(
        weights, config=str(source / "transformer"), low_cpu_mem_usage=True, **options
    )
    vae = Float32Decoder.from_pretrained(source, subfolder="vae", **options).float()
    text_encoder_2 = T5EncoderModel.from_pretrained(
        source / "text_encoder_2", **options
    )
    pipe = MLUFluxPipeline.from_pretrained(
        source,
        transformer=transformer,
        vae=vae,
        text_encoder_2=text_encoder_2,
        **options,
    )
    # Restore the two slow tokenizers used by the benchmark.
    pipe.tokenizer = CLIPTokenizer.from_pretrained(
        source / "tokenizer", local_files_only=True
    )
    pipe.tokenizer_2 = T5Tokenizer.from_pretrained(
        source / "tokenizer_2", local_files_only=True
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
