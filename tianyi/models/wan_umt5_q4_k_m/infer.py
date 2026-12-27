"""Encode text with the Wan UMT5-XXL Q4_K_M conditioning model."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

ENCODER_FILE = "umt5-xxl-encoder-q4-k-m.gguf"


def load_encoder(plugin="/opt/ComfyUI/custom_nodes/ComfyUI-GGUF", *, loader=None):
    import folder_paths
    import nodes

    checkpoint = Path(
        hf_hub_download(
            "wangkanai/wan22-qx-encoders-gguf",
            filename=f"text_encoders/{ENCODER_FILE}",
            revision="e16b1c53294307f462d57ccfe6fa86ac46258282",
        )
    )
    folder_paths.add_model_folder_path("clip", str(checkpoint.parent))
    folder_paths.add_model_folder_path("clip_gguf", str(checkpoint.parent))
    if loader is None:
        asyncio.run(nodes.load_custom_node(plugin))
        loader = nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]()
    clip = loader.load_clip(checkpoint.name, type="wan")[0]
    text_encode = nodes.CLIPTextEncode().encode

    @torch.inference_mode()
    def encode(text):
        conditioning = text_encode(clip, text)[0][0][0].float().cpu()
        pooled = conditioning.mean(dim=1).squeeze(0)
        return pooled / pooled.norm()

    return encode


def embed(texts, encode):
    embeddings = {text: encode(text) for text in dict.fromkeys(texts)}
    return torch.stack([embeddings[text] for text in texts]).numpy()


def main(load=load_encoder):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", nargs="+")
    inputs.add_argument("--requests", type=Path, help="JSON array of strings")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    texts = json.loads(args.requests.read_text()) if args.requests else args.text

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embed(texts, load()))


if __name__ == "__main__":
    main()
