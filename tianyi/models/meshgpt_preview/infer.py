"""Generate a low-poly triangle mesh from text with MeshGPT-preview."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

CONFIG = Path(__file__).with_name("config.json")


def load_model(checkpoint, device="cuda"):
    import torch
    from meshgpt_pytorch import MeshTransformer

    torch.set_num_threads(4)
    path = hf_hub_download(**checkpoint)
    return MeshTransformer.init_and_load(path, strict=True).eval().to(device)


def generate(model, prompt, output, seed, *, temperature, max_seq_len):
    import torch

    torch.manual_seed(seed)
    with torch.inference_mode():
        coords, mask = model.generate(
            texts=[prompt], temperature=temperature, max_seq_len=max_seq_len
        )
    faces = coords[0].float().cpu()[mask[0].cpu()].numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for vertex in faces.reshape(-1, 3):
            stream.write("v " + " ".join(map(str, vertex)) + "\n")
        for index in range(1, 3 * len(faces) + 1, 3):
            stream.write(f"f {index} {index + 1} {index + 2}\n")


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    model = load_model(config["checkpoint"], device)
    generate(
        model,
        args.prompt,
        args.output,
        args.seed,
        temperature=config["temperature"],
        max_seq_len=config["max_seq_len"],
    )


if __name__ == "__main__":
    main()
