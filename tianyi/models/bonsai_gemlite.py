"""Sample native GemLite-quantized Bonsai Image checkpoints on an A100."""

import json
from pathlib import Path

import torch
from backend_gpu.pipeline_gpu import GpuPipeline
from gemlite.core import GEMLITE_TRITON_CONFIG_CACHE
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def run_cli(config_path, description):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    transformer = checkpoint / config["transformer"]
    encoder = checkpoint / "text_encoder-hqq-4bit"
    pipe = GpuPipeline(
        backend=config["backend"],
        binary_transformer_path=transformer,
        ternary_transformer_path=transformer,
        text_encoder_path=encoder,
        tokenizer_path=str(encoder / "tokenizer"),
        vae_path=checkpoint / "vae",
        device="cuda:0",
    )
    pipe.prewarm()
    # The publisher cache repeats Triton's num_stages as a kernel keyword.
    for kernel in GEMLITE_TRITON_CONFIG_CACHE["GEMM"].values():
        if "NUM_STAGES" in kernel:
            if kernel["NUM_STAGES"] != kernel["num_stages"]:
                raise ValueError("Conflicting GemLite compiler stage counts")
            del kernel["NUM_STAGES"]
    with torch.inference_mode():
        for request in requests:
            png = pipe.generate_png(
                prompt=request["prompt"], seed=request["seed"], **config["sampling"]
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(png)
