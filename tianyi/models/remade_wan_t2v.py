"""Generate two-rank Wan2.1 videos with Remade's native transformer adapters."""

# Wan pipeline and attention adaptations: Copyright 2024–2025 The Alibaba Wan Team Authors.
# Licensed under Apache-2.0. The adapter merge and SDPA binding follow the recorded run.

import json
import os
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from wan.configs import WAN_CONFIGS
from wan.distributed.fsdp import shard_model
from wan.modules.model import WanModel, rope_apply
from wan.modules.t5 import T5EncoderModel
from wan.modules.vae import WanVAE
from wan.text2video import WanT2V
from wan.utils.utils import cache_video

from tianyi.models.video_diffusion import read_requests


def sdpa(query, key, value, lengths):
    # Each request has one sample. Drop padded keys before attention.
    if lengths is not None:
        end = int(lengths[0])
        key, value = key[:, :end], value[:, :end]
    heads = [
        tensor.transpose(1, 2).to(torch.bfloat16) for tensor in (query, key, value)
    ]
    result = torch.nn.functional.scaled_dot_product_attention(*heads)
    return result.transpose(1, 2).contiguous().to(query.dtype).flatten(2)


def self_attention(module, x, seq_lens, grid_sizes, freqs):
    shape = (x.shape[0], -1, module.num_heads, module.head_dim)
    query = rope_apply(module.norm_q(module.q(x)).view(shape), grid_sizes, freqs)
    key = rope_apply(module.norm_k(module.k(x)).view(shape), grid_sizes, freqs)
    return module.o(sdpa(query, key, module.v(x).view(shape), seq_lens))


def cross_attention(module, x, context, context_lens):
    shape = (x.shape[0], -1, module.num_heads, module.head_dim)
    query = module.norm_q(module.q(x)).view(shape)
    key = module.norm_k(module.k(context)).view(shape)
    return module.o(sdpa(query, key, module.v(context).view(shape), context_lens))


@torch.no_grad()
def merge_adapter(model, path, image_pairs):
    layers = dict(model.named_modules())
    applied = omitted = 0
    with safe_open(path, framework="pt", device="cpu") as weights:
        for key in weights.keys():
            if not key.endswith(".lora_A.weight"):
                continue
            prefix = key.removesuffix(".lora_A.weight")
            name = prefix.removeprefix("diffusion_model.")
            if (
                name.endswith((".cross_attn.k_img", ".cross_attn.v_img"))
                and name not in layers
            ):
                omitted += 1
                continue
            layer = layers[name].weight
            a = weights.get_tensor(key).float()
            b = weights.get_tensor(prefix + ".lora_B.weight").float()
            layer.add_((b @ a).to(layer.dtype))
            applied += 1
    if (applied, omitted) != (400, image_pairs):
        raise ValueError(
            f"Unexpected Wan adapter mapping: applied {applied}, omitted {omitted}"
        )


class RemadePipeline(WanT2V):
    """Insert the adapter on CPU before the native distribution step."""

    def __init__(self, checkpoint, adapter, options, rank, device, shard):
        config = WAN_CONFIGS["t2v-14B"]
        self.config = config
        self.rank = rank
        self.device = torch.device("cuda", device)
        self.t5_cpu = True
        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype
        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.sp_size = 1
        self.sample_neg_prompt = config.sample_neg_prompt
        text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=str(checkpoint / config.t5_checkpoint),
            tokenizer_path=str(checkpoint / config.t5_tokenizer),
        )
        self.vae = WanVAE(
            vae_pth=str(checkpoint / config.vae_checkpoint), device=self.device
        )
        model = WanModel.from_pretrained(str(checkpoint)).eval().requires_grad_(False)
        merge_adapter(model, adapter, options["image_pairs"])
        for block in model.blocks:
            block.self_attn.forward = MethodType(self_attention, block.self_attn)
            block.cross_attn.forward = MethodType(cross_attention, block.cross_attn)
        dist.barrier()
        self.model = shard(model, device_id=device)
        if options.get("cache_negative_prompt"):
            negative = text_encoder([self.sample_neg_prompt], torch.device("cpu"))

            def encode(prompts, target):
                return (
                    negative
                    if prompts == [self.sample_neg_prompt]
                    else text_encoder(prompts, target)
                )

            self.text_encoder = encode
        else:
            self.text_encoder = text_encoder


def run_adapter(directory, description, *, format_prompt=str, shard=shard_model):
    requests = read_requests(description)
    config = json.loads((directory / "config.json").read_text())
    generate_requests(config, requests, format_prompt=format_prompt, shard=shard)


def generate_requests(config, requests, *, format_prompt=str, shard=shard_model):
    rank = int(os.environ["RANK"])
    device = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(config.get("threads", 4))
    checkpoint = json.loads(Path(__file__).with_suffix(".json").read_text())
    base = Path(snapshot_download(**checkpoint))
    adapter = hf_hub_download(**config["adapter"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        pipe = RemadePipeline(base, adapter, config, rank, device, shard)
        with torch.inference_mode():
            for row in requests:
                prompt = format_prompt(row["prompt"])
                video = pipe.generate(prompt, seed=row["seed"], **config["sampling"])
                if rank == 0:
                    output = Path(row["output"])
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if (
                        cache_video(
                            video[None],
                            save_file=str(output),
                            fps=config["fps"],
                            nrow=1,
                            normalize=True,
                            value_range=(-1, 1),
                        )
                        is None
                    ):
                        raise RuntimeError(f"Wan failed to encode {output}")
                dist.barrier()
    finally:
        dist.destroy_process_group()
