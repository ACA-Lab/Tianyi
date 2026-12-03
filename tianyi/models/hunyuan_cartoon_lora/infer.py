"""Sample clips with the rank-64 HunyuanVideo Cartoon LoRA."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

from tianyi.models.hunyuan_native import generate_clips
from tianyi.models.video_diffusion import read_requests


@torch.no_grad()
def fuse_cartoon(transformer, adapter):
    with safe_open(adapter, framework="pt", device="cpu") as state:
        for key in state.keys():
            if key.endswith(".lora_A.weight"):
                name = key.removeprefix("diffusion_model.").removesuffix(
                    ".lora_A.weight"
                )
                weight = transformer.get_submodule(name).weight
                down = state.get_tensor(key).to(weight.device, torch.float32)
                up = state.get_tensor(key.replace(".lora_A.", ".lora_B.")).to(
                    weight.device, torch.float32
                )
                weight.add_((up @ down).to(weight.dtype))


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = Path(snapshot_download(**config["base"]))
    encoders = Path(snapshot_download(**config["encoders"]))
    adapter = hf_hub_download(**config["adapter"])
    with TemporaryDirectory(prefix="hunyuan-cartoon-") as folder:
        root = Path(folder)
        (root / "hunyuan-video-t2v-720p").symlink_to(base / "hunyuan-video-t2v-720p")
        for name in ("text_encoder", "text_encoder_2"):
            (root / name).symlink_to(encoders / name)
        generate_clips(
            root,
            config["sampling"],
            requests,
            config["fps"],
            configure=partial(fuse_cartoon, adapter=adapter),
        )


if __name__ == "__main__":
    main()
