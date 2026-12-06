"""Generate FBAnimeGAN images with the ONNX graphs converted to MLU PyTorch."""

import argparse
import json
import warnings
from hashlib import file_digest
from pathlib import Path

import numpy as np
import onnx
import onnx2torch
import torch
import torch_mlu
from huggingface_hub import hf_hub_download
from PIL import Image

from .dynamic_conv_adapter import install

CONFIG = Path(__file__).resolve().parents[3] / "models/fbanime_gan/config.json"


def load_generator(source, filename, expected_sha256, device):
    checkpoint = hf_hub_download(filename=filename, **source)
    with open(checkpoint, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {filename}")
    graph = onnx.load(checkpoint, load_external_data=False)
    model = onnx2torch.convert(graph, save_input_names=True, attach_onnx_mapping=True)
    return model.eval().to(device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    device = torch.device("mlu:0")
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )
    torch.backends.mlu.matmul.allow_tf32 = True
    torch_mlu.backends.cnnl.set_flags(_allow_tf32=True, _fp32_precision=None)
    install()
    model = config["model"]
    digests = config["checkpoint_sha256"]
    mapping = load_generator(model, "g_mapping.onnx", digests["g_mapping.onnx"], device)
    synthesis = load_generator(
        model, "g_synthesis.onnx", digests["g_synthesis.onnx"], device
    )

    sampling = config["sampling"]
    psi = torch.tensor(sampling["psi"], dtype=torch.float32, device=device)
    noise = torch.tensor(sampling["noise"], dtype=torch.float32, device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        seed = sampling["first_seed"] + index
        latent = (
            np.random.default_rng(seed).standard_normal((1, 1024)).astype(np.float32)
        )
        mapped = mapping(torch.from_numpy(latent).to(device), psi)
        if mapped.device != device or not torch.isfinite(mapped).all():
            raise ValueError(f"Invalid mapping output at seed {seed}")
        raw = synthesis(mapped, noise)
        if (
            raw.device != device
            or raw.shape != (1, 3, 1024, 512)
            or not torch.isfinite(raw).all()
        ):
            raise ValueError(f"Invalid image at seed {seed}: {raw.shape}")
        rgb = np.clip(
            np.rint((raw[0].float().cpu().numpy().transpose(1, 2, 0) + 1) * 127.5),
            0,
            255,
        )
        Image.fromarray(rgb.astype(np.uint8)).save(
            args.output_dir / f"sample_{index:03d}_seed_{seed}.png"
        )


if __name__ == "__main__":
    main()
