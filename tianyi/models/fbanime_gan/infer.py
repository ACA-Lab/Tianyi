"""Generate full-body anime characters with the FBAnimeGAN ONNX generator."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image


def load_session(source, filename, *, provider="CUDAExecutionProvider", rewrite=None):
    checkpoint = hf_hub_download(filename=filename, **source)
    model = rewrite(checkpoint) if rewrite else checkpoint
    session = ort.InferenceSession(model, providers=[provider, "CPUExecutionProvider"])
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"{provider} is unavailable for {filename}")
    return session


def generate_image(mapping, synthesis, latent, psi, noise):
    mapped = mapping.run(None, {"z": latent, "psi": psi})[0]
    return synthesis.run(None, {"w": mapped, "noise": noise})[0]


def main(load=load_session, *, generate=generate_image):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    mapping = load(config["model"], "g_mapping.onnx")
    synthesis = load(config["model"], "g_synthesis.onnx")
    sampling = config["sampling"]
    psi = np.array(sampling["psi"], dtype=np.float32)
    noise = np.array(sampling["noise"], dtype=np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.shard_index, args.count, args.shard_count):
        seed = sampling["first_seed"] + index
        latent = (
            np.random.default_rng(seed).standard_normal((1, 1024)).astype(np.float32)
        )
        raw = generate(mapping, synthesis, latent, psi, noise)
        if raw.shape != (1, 3, 1024, 512) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid image at seed {seed}: {raw.shape}")
        rgb = np.clip(np.rint((raw[0].transpose(1, 2, 0) + 1) * 127.5), 0, 255)
        Image.fromarray(rgb.astype(np.uint8)).save(
            args.output_dir / f"sample_{index:03d}_seed_{seed}.png"
        )


if __name__ == "__main__":
    main()
