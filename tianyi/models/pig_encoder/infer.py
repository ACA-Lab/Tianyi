import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download


def load_encoder(seed_device=torch.cuda.manual_seed_all, *, pool_on_cpu=False):
    import folder_paths
    from nodes import CLIPTextEncode

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    weight = Path(
        hf_hub_download(
            config["repo_id"], config["weight_file"], revision=config["revision"]
        )
    )
    for category in ("clip", "text_encoders"):
        folder_paths.add_model_folder_path(category, str(weight.parent))
    loader = import_module("calcuis-gguf.pig").ClipLoaderGGUF()
    clip = loader.load_clip(weight.name, type=config["clip_type"])[0]
    node = CLIPTextEncode()

    def encode(text, seed):
        torch.manual_seed(seed)
        seed_device(seed)
        tokens = node.encode(clip, text)[0][0][0]
        if pool_on_cpu:
            tokens = tokens.cpu()
        return tokens[0].float().mean(dim=0).detach().cpu().numpy()

    return encode


def main(load=load_encoder):
    parser = argparse.ArgumentParser(
        description="Encode text with the Pig GGUF text conditioner"
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vector = load()(args.text, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.save(output, vector)


if __name__ == "__main__":
    main()
