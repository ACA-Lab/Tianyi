"""Run the original Bonsai image pipeline with MLU GemLite layers."""

import json
import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


def run_cli(config_path, description):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())

    sys.modules["transformer_engine"] = None
    sys.modules["triton"] = None
    import transformers.integrations.deepspeed as deepspeed
    from backend_gpu.pipeline_gpu import GpuPipeline
    from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed
    from huggingface_hub import snapshot_download

    deepspeed.is_deepspeed_available = lambda: False
    set_precision()
    torch.set_num_threads(4)
    position_embeddings = Flux2PosEmbed.forward

    def embed_on_cpu(module, ids):
        return tuple(
            value.to(ids.device) for value in position_embeddings(module, ids.cpu())
        )

    Flux2PosEmbed.forward = embed_on_cpu
    try:
        snapshot = Path(snapshot_download(**config["checkpoint"]))
        transformer = snapshot / config["transformer"]
        encoder = snapshot / "text_encoder-hqq-4bit"
        pipe = GpuPipeline(
            backend=config["backend"],
            binary_transformer_path=transformer,
            ternary_transformer_path=transformer,
            text_encoder_path=encoder,
            tokenizer_path=str(encoder / "tokenizer"),
            vae_path=snapshot / "vae",
            device="mlu:0",
        )
        pipe.prewarm()
        with torch.inference_mode():
            for request in requests:
                data = pipe.generate_png(
                    prompt=request["prompt"], seed=request["seed"], **config["sampling"]
                )
                path = Path(request["output"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    finally:
        Flux2PosEmbed.forward = position_embeddings
