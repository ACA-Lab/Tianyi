"""Generate short text-to-video clips with MobileWan's pruned ReHyAT transformer."""

import json
from pathlib import Path

import torch
from diffusers import WanPipeline, WanTransformer3DModel
from huggingface_hub import snapshot_download
from sample import (
    PRUNING_PLAN_PATH,
    REHYAT_NUM_BLOCKS,
    apply_pruning_plan,
    load_pruning_plan,
    load_transformer,
    set_scheduler,
    surgery,
    write_video,
)

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests


def load_pipeline(config):
    base = download_files(**config["base"])
    weights = snapshot_download(**config["checkpoint"])
    dtype = torch.float16
    transformer_config = WanTransformer3DModel.load_config(base / "transformer")
    transformer = WanTransformer3DModel.from_config(transformer_config).to(dtype=dtype)
    pipe = WanPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=dtype, local_files_only=True
    )
    first_block = min(2, 30 - REHYAT_NUM_BLOCKS)
    with torch.inference_mode():
        surgery(
            pipe.transformer, list(range(first_block, first_block + REHYAT_NUM_BLOCKS))
        )
        apply_pruning_plan(pipe.transformer, load_pruning_plan(PRUNING_PLAN_PATH))
        load_transformer(pipe.transformer, weights)
        pipe.vae.encoder = torch.nn.Identity()
        set_scheduler(pipe, "flow_euler")
        return pipe.to("cuda:0")


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(8)
    pipe = load_pipeline(config)
    for request in requests:
        with torch.inference_mode():
            frames = pipe(
                [request["prompt"]],
                generator=torch.Generator("cpu").manual_seed(request["seed"]),
                **config["sampling"],
            ).frames[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(output, frames, fps=config["fps"], high_quality=False)


if __name__ == "__main__":
    main()
