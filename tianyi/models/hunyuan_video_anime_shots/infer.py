"""Sample AnimeShots clips with the native HunyuanVideo transformer."""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from tianyi.models.hunyuan_video_anime_shots.checkpoint import prepare_checkpoint
from tianyi.models.video_diffusion import read_requests


@torch.no_grad()
def fuse_lora(transformer, adapter):
    settings = json.loads((adapter / "adapter_config.json").read_text())
    scale = settings["lora_alpha"] / settings["r"]
    with safe_open(adapter / "adapter_model.safetensors", framework="pt") as tensors:
        for name in tensors.keys():
            if name.endswith(".lora_A.weight"):
                target = name.removeprefix("transformer.").removesuffix(
                    ".lora_A.weight"
                )
                weight = transformer.get_submodule(target).weight
                down = tensors.get_tensor(name).to(weight.device, torch.float32)
                up = tensors.get_tensor(
                    name.removesuffix(".lora_A.weight") + ".lora_B.weight"
                ).to(weight.device, torch.float32)
                weight.add_((up @ down).to(weight.dtype), alpha=scale)


def load_model(config, *, device=None, base=None):
    if base is None:
        base = prepare_checkpoint(config)
    # The native package resolves its encoder and VAE paths at import time.
    os.environ["MODEL_BASE"] = str(base)
    from hyvideo.config import parse_args
    from hyvideo.inference import HunyuanVideoSampler

    sampling = config["sampling"]
    args = parse_args(
        argv=[
            "--model-base",
            str(base),
            "--dit-weight",
            str(
                base / "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
            ),
            "--video-size",
            str(sampling["height"]),
            str(sampling["width"]),
            "--video-length",
            str(sampling["video_length"]),
            "--infer-steps",
            str(sampling["infer_steps"]),
            "--cfg-scale",
            str(sampling["guidance_scale"]),
            "--embedded-cfg-scale",
            str(sampling["embedded_guidance_scale"]),
            "--flow-shift",
            str(sampling["flow_shift"]),
            "--seed",
            "42",
            "--prompt",
            "anime <subject> <description>",
            "--flow-reverse",
            "--use-cpu-offload",
        ]
    )
    sampler = HunyuanVideoSampler.from_pretrained(base, args=args, device=device)
    fuse_lora(sampler.model, Path(snapshot_download(**config["adapter"])) / "v0.1")
    vae = sampler.pipeline.vae
    vae.enable_tiling()
    vae.enable_slicing()
    for attr, value in config["vae_tiles"].items():
        setattr(vae, attr, value)
    sampler.args.vae_tiling = True
    return sampler


def main(loader=load_model):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampler = loader(config)
    from hyvideo.utils.file_utils import save_videos_grid

    for row in requests:
        prompt = row["prompt"]
        if not prompt.lstrip().startswith("anime"):
            prompt = "anime " + prompt.lstrip()
        result = sampler.predict(prompt=prompt, seed=row["seed"], **config["sampling"])
        output = Path(row["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        save_videos_grid(
            result["samples"][0].unsqueeze(0), str(output), fps=config["fps"]
        )


if __name__ == "__main__":
    main()
