"""Generate 480p clips with LongCat-Video and two-GPU context parallelism."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from longcat_video.context_parallel import context_parallel_util
from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
from longcat_video.modules.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from longcat_video.pipeline_longcat_video import LongCatVideoPipeline
from torchvision.io import write_video
from transformers import AutoTokenizer, UMT5EncoderModel


class OffloadedPromptPipeline(LongCatVideoPipeline):
    def encode_prompt(self, *args, **kwargs):
        self.text_encoder.to(self.device)
        embeddings = super().encode_prompt(*args, **kwargs)
        # The DiT and T5 cannot stay resident together during sampling on 40 GB A100s.
        self.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        return embeddings


def load_pipeline(config, device):
    root = snapshot_download(**config["checkpoint"])
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(root, subfolder="tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(
        root, subfolder="text_encoder", torch_dtype=dtype
    )
    vae = AutoencoderKLWan.from_pretrained(root, subfolder="vae", torch_dtype=dtype)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root, subfolder="scheduler"
    )
    dit = LongCatVideoTransformer3DModel.from_pretrained(
        root,
        subfolder="dit",
        cp_split_hw=context_parallel_util.get_optimal_split(
            context_parallel_util.get_cp_size()
        ),
        torch_dtype=dtype,
    )
    pipe = OffloadedPromptPipeline(tokenizer, encoder, vae, scheduler, dit)
    pipe.to(device)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    return pipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/longcat_video.mp4")
    )
    args = parser.parse_args()

    if args.requests:
        with args.requests.open() as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=24))
    rank = dist.get_rank()
    context_parallel_util.init_context_parallel(
        context_parallel_size=2, global_rank=rank, world_size=dist.get_world_size()
    )

    try:
        pipe = load_pipeline(config, device)
        for request in requests:
            generator = torch.Generator(device=device).manual_seed(
                request["seed"] + rank
            )
            frames = pipe.generate_t2v(
                prompt=request["prompt"], generator=generator, **config["sampling"]
            )[0]
            if rank == 0:
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                video = (
                    (torch.from_numpy(np.array(frames)) * 255)
                    .clamp(0, 255)
                    .to(torch.uint8)
                )
                write_video(
                    str(output),
                    video,
                    fps=config["fps"],
                    video_codec="libx264",
                    options={"crf": "18"},
                )
        dist.barrier(device_ids=[device])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
