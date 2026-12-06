"""Generate HunyuanVideo clips with the native single-device sampler."""

import json
import os
import random
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

from tianyi.models.video_diffusion import read_requests


def generate_clips(root, sampling, requests, fps, *, configure=None, device=None):
    # HunyuanVideo resolves its VAE and text-encoder paths when imported.
    os.environ["MODEL_BASE"] = str(root)
    from hyvideo.config import parse_args
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.utils.file_utils import save_videos_grid

    first = requests[0]
    args = parse_args(
        argv=[
            "--model-base",
            str(root),
            "--dit-weight",
            str(
                root / "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
            ),
            "--video-size",
            str(sampling["height"]),
            str(sampling["width"]),
            "--video-length",
            str(sampling["video_length"]),
            "--infer-steps",
            str(sampling["infer_steps"]),
            "--embedded-cfg-scale",
            str(sampling["embedded_guidance_scale"]),
            "--flow-shift",
            str(sampling["flow_shift"]),
            "--prompt",
            first["prompt"],
            "--seed",
            str(first["seed"]),
            "--flow-reverse",
            "--use-cpu-offload",
        ]
    )
    sampler = HunyuanVideoSampler.from_pretrained(root, args=args, device=device)
    if configure:
        configure(sampler.model)
    accelerator = torch.cuda if device is None else torch.get_device_module(device)
    with torch.inference_mode():
        for row in requests:
            seed = row["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            accelerator.manual_seed_all(seed)
            video = sampler.predict(
                prompt=row["prompt"],
                seed=seed,
                negative_prompt=args.neg_prompt,
                **sampling,
            )["samples"][0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_videos_grid(video.unsqueeze(0), str(output), fps=fps)


def generate_lora_clips(config_path, description, fuse, *, device=None, prepare=None):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    base = Path(snapshot_download(**config["base"]))
    encoders = Path(snapshot_download(**config["encoders"]))
    adapter = hf_hub_download(**config["adapter"])
    if prepare:
        prepare(base, Path(adapter))
    with TemporaryDirectory(prefix="hunyuan-lora-") as folder:
        root = Path(folder)
        (root / "hunyuan-video-t2v-720p").symlink_to(base / "hunyuan-video-t2v-720p")
        for name in ("text_encoder", "text_encoder_2"):
            (root / name).symlink_to(encoders / name)
        generate_clips(
            root,
            config["sampling"],
            requests,
            config["fps"],
            configure=partial(fuse, adapter=adapter),
            device=device,
        )


@torch.no_grad()
def fuse_ab_adapter(transformer, adapter, *, prefix, strength):
    with safe_open(adapter, framework="pt", device="cpu") as state:
        for key in state.keys():
            if key.endswith(".lora_A.weight"):
                name = key.removeprefix(prefix).removesuffix(".lora_A.weight")
                weight = transformer.get_submodule(name).weight
                down = state.get_tensor(key).to(weight.device, torch.float32)
                up = state.get_tensor(key.replace(".lora_A.", ".lora_B.")).to(
                    weight.device, torch.float32
                )
                weight.add_((up @ down).to(weight.dtype), alpha=strength)
