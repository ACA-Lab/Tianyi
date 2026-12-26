"""Generate images from the packed Bonsai Image Ternary 4B MLX weights on C500."""

import ctypes
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import Qwen2TokenizerFast

from tianyi.models.video_diffusion import read_requests

from .quantization import LIB
from .text_encoder import encode
from .transformer import Klein
from .vae import decode, load_decoder

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/bonsai_image_ternary_4b_mlx/config.json"
)

# FlowMatch Euler schedule produced by MLX for four steps at 1024 × 1024.
SIGMAS = torch.tensor(
    [1.0, 0.9673840403556824, 0.908143937587738, 0.7671999335289001, 0.0]
)

normal = ctypes.CDLL(str(LIB / "normal.so")).mlx_norm
normal.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
normal.restype = None


def initial_noise(seed, height, width):
    noise = torch.empty(1, 128, height // 16, width // 16)
    normal(seed, noise.numel(), noise.data_ptr(), None)
    return noise.bfloat16().flatten(2).transpose(1, 2).contiguous()


def packed_weights(path):
    weights = load_file(path, device="cpu")
    return {
        name: tensor.view(torch.int32) if tensor.dtype == torch.uint32 else tensor
        for name, tensor in weights.items()
    }


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    sampling = config["sampling"]
    root = Path(snapshot_download(**config["checkpoint"]))
    tokenizer = Qwen2TokenizerFast.from_pretrained(
        root / "tokenizer", local_files_only=True
    )
    text = packed_weights(root / "text_encoder-mlx-4bit/model.safetensors")
    model = Klein(
        packed_weights(
            root / "transformer-packed-mflux/diffusion_pytorch_model.safetensors"
        ),
        torch.device("cuda:0"),
    )
    decoder = load_decoder(root / "vae/diffusion_pytorch_model.safetensors")
    for request in requests:
        prompt = encode(
            request["prompt"], tokenizer, text, sampling["max_sequence_length"]
        )
        latents = initial_noise(
            request["seed"], sampling["height"], sampling["width"]
        ).to(model.device)
        for i in range(sampling["num_inference_steps"]):
            noise = model(latents, prompt, (SIGMAS[i] * 1000).item())
            latents = latents + (SIGMAS[i + 1] - SIGMAS[i]).to(latents) * noise
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        decode(latents, decoder).save(output)


if __name__ == "__main__":
    main()
