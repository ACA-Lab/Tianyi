"""Run Remade's native Wan2.1 T2V adapters on two MLU590 cards."""

import json
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_fp32_autocast import install

MODELS = Path(__file__).resolve().parents[2] / "models"


def sdpa(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    if window_size != (-1, -1) or q.shape[0] != 1 or k.shape[0] != 1:
        raise ValueError("Wan T2V expects one sample and full attention")
    q_len = q.shape[1] if q_lens is None else int(q_lens[0])
    k_len = k.shape[1] if k_lens is None else int(k_lens[0])
    query = q[:, :q_len].transpose(1, 2).to(dtype)
    key = k[:, :k_len].transpose(1, 2).to(dtype)
    value = v[:, :k_len].transpose(1, 2).to(dtype)
    if q_scale is not None:
        query = query * q_scale
    output = (
        torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        .transpose(1, 2)
        .contiguous()
        .to(q.dtype)
    )
    if q_len < q.shape[1]:
        output = torch.nn.functional.pad(output, (0, 0, 0, 0, 0, q.shape[1] - q_len))
    return output


def initial_noise():
    from tianyi.platforms.MLU_590.a100_noise import normal_noise

    randn = torch.randn

    def draw(*args, generator, **kwargs):
        # Preserve Wan's generator state for the solver.
        native = randn(*args, generator=generator, **kwargs)
        values, _ = normal_noise(generator.initial_seed(), native.numel())
        return torch.from_numpy(values).reshape_as(native).to(native)

    return patch.object(torch, "randn", draw)


def run(
    model, description, *, format_prompt=str, use_a100_noise=False, stream_rope=False
):
    requests = read_requests(description)
    config = json.loads((MODELS / model / "config.json").read_text())
    options = json.loads((MODELS / "remade_wan_t2v.json").read_text())
    base = snapshot_download(**options)
    adapter = hf_hub_download(**config["adapter"])

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.mlu.device_count() != 2:
        raise RuntimeError("Remade Wan2.1 T2V requires two MLU cards")
    device = torch.device("mlu", local_rank)
    torch.mlu.set_device(device)
    torch.set_num_threads(config.get("threads", 4))
    set_precision()
    install()

    from wan.configs import WAN_CONFIGS
    from wan.modules import model as wan_model
    from wan.text2video import WanT2V
    from wan.utils.utils import cache_video

    from tianyi.models.remade_wan_t2v import merge_adapter

    def attach_adapter(dit):
        merge_adapter(dit, adapter, config["image_pairs"])

    if stream_rope:
        from tianyi.platforms.MLU_590.wan_rotary import phases
        from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation

        rotate = streamed_rotation(fp32_output=True)

        def rope_apply(x, grid_sizes, freqs):
            (grid,) = grid_sizes.tolist()
            return rotate(x.contiguous(), phases(freqs, *grid), 1024)

        wan_model.rope_apply = rope_apply
    wan_model.flash_attention = sdpa
    dist.init_process_group("cncl", timeout=timedelta(hours=2), device_id=device)
    try:
        pipe = WanT2V(
            WAN_CONFIGS["t2v-14B"],
            base,
            device_id=local_rank,
            rank=rank,
            dit_fsdp=True,
            t5_cpu=True,
            model_transform=attach_adapter,
        )
        encode = pipe.text_encoder
        negative_prompt = [pipe.sample_neg_prompt]
        negative = encode(negative_prompt, torch.device("cpu"))

        def encode_prompt(prompts, target):
            return negative if prompts == negative_prompt else encode(prompts, target)

        pipe.text_encoder = encode_prompt
        for request in requests:
            noise = initial_noise() if use_a100_noise else nullcontext()
            with torch.inference_mode(), noise:
                video = pipe.generate(
                    format_prompt(request["prompt"]),
                    seed=request["seed"],
                    **config["sampling"],
                )
            dist.barrier()
            if rank == 0:
                output = Path(request["output"])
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
