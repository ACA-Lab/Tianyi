"""Generate clips with one of the HYVReward adapters on HunyuanVideo FP8."""

import argparse
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import parse_video_requests

VIDEO_DIRECTORY = "hunyuan-video-t2v-720p"
SAMPLING = {"height": 480, "width": 832, "video_length": 65, "infer_steps": 35}


@torch.no_grad()
def fuse_adapter(model, path):
    from hyvideo.modules.fp8_optimization import fp8_activation_dequant

    with safe_open(path, framework="pt", device="cpu") as weights:
        alpha = float(weights.metadata()["ss_network_alpha"])
        for name in sorted(weights.keys()):
            if not name.endswith(".lora_A.weight"):
                continue
            target = name.removeprefix("diffusion_model.").removesuffix(
                ".lora_A.weight"
            )
            layer = model.get_submodule(target)
            down = weights.get_tensor(name).to(layer.weight.device, torch.float32)
            up = weights.get_tensor(
                name.replace(".lora_A.weight", ".lora_B.weight")
            ).to(layer.weight.device, torch.float32)
            if layer.weight.dtype == torch.float8_e4m3fn:
                scale = layer.fp8_scale.to(layer.weight.device)
                layer.weight = torch.nn.Parameter(
                    fp8_activation_dequant(layer.weight, scale, torch.bfloat16)
                )
                layer.forward = layer.original_forward
            layer.weight.add_(
                (up @ down).to(layer.weight.dtype), alpha=alpha / down.shape[0]
            )


def prepare_vae(vae, device):
    accelerator = torch.cuda if device is None else torch.get_device_module(device)
    vae.enable_tiling()
    vae.enable_slicing()
    vae.tile_sample_min_tsize = 16
    vae.tile_latent_min_tsize = 4
    vae.tile_sample_min_size = 256
    vae.tile_latent_min_size = 32
    decode = vae.decode

    def decode_tiled(latents, *args, **kwargs):
        gc.collect()
        accelerator.empty_cache()
        return decode(latents, *args, **kwargs)

    vae.decode = decode_tiled


def generate(root, adapter, requests, *, encode=None, device=None):
    # The native loader resolves weight paths at import time.
    os.environ["MODEL_BASE"] = str(root)
    from hyvideo.config import parse_args
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.modules import models

    if encode is None:
        from hyvideo.utils.file_utils import save_videos_grid as encode

    attention = models.attention

    def sdpa(*args, **kwargs):
        kwargs["mode"] = "torch"
        return attention(*args, **kwargs)

    models.attention = sdpa
    args = parse_args(
        argv=[
            "--model-base",
            str(root),
            "--dit-weight",
            str(root / VIDEO_DIRECTORY / "transformers/mp_rank_00_model_states_fp8.pt"),
            "--video-size",
            str(SAMPLING["height"]),
            str(SAMPLING["width"]),
            "--video-length",
            str(SAMPLING["video_length"]),
            "--infer-steps",
            str(SAMPLING["infer_steps"]),
            "--cfg-scale",
            "1.0",
            "--embedded-cfg-scale",
            "6.0",
            "--flow-shift",
            "7.0",
            "--flow-reverse",
            "--use-fp8",
            "--use-cpu-offload",
            "--prompt",
            requests[0]["prompt"],
            "--seed",
            str(requests[0]["seed"]),
        ]
    )
    sampler = HunyuanVideoSampler.from_pretrained(root, args=args, device=device)
    fuse_adapter(sampler.model, adapter)
    prepare_vae(sampler.pipeline.vae, device)
    sampler.args.vae_tiling = True
    for request in requests:
        sample = sampler.predict(
            prompt=request["prompt"],
            seed=request["seed"],
            negative_prompt=None,
            guidance_scale=1.0,
            num_videos_per_prompt=1,
            flow_shift=7.0,
            batch_size=1,
            embedded_guidance_scale=6.0,
            **SAMPLING,
        )["samples"][0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        encode(sample.unsqueeze(0), str(output), fps=24)


def main(*, encode=None, device=None, variant=None, prepare=None):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    if variant is None:
        parser.add_argument(
            "--variant", choices=config["vbench_variants"], required=True
        )
    else:
        parser.set_defaults(variant=variant)
    args, requests = parse_video_requests(parser)
    adapter = hf_hub_download(
        **config["adapter"], filename=config["vbench_variants"][args.variant]
    )
    base = Path(snapshot_download(**config["base"]))
    llama = Path(snapshot_download(**config["llama"]))
    clip = download_files(**config["clip"])
    with TemporaryDirectory(prefix="hyv-reward-") as directory:
        root = Path(directory)
        (root / VIDEO_DIRECTORY).symlink_to(base / VIDEO_DIRECTORY)
        for target, snapshot in (("text_encoder", llama), ("text_encoder_2", clip)):
            encoder = root / target
            encoder.mkdir()
            for subdir in ("text_encoder", "tokenizer"):
                for source in (snapshot / subdir).iterdir():
                    (encoder / source.name).symlink_to(source)
        if prepare:
            prepare(root, Path(adapter))
        generate(root, adapter, requests, encode=encode, device=device)


if __name__ == "__main__":
    main()
