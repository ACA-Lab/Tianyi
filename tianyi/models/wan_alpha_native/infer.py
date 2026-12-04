"""Generate native Wan-Alpha RGBA clips and neutral-gray RGB previews."""

import fcntl
import io
import json
import os
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tianyi.models.video_diffusion import read_requests, write_video

CONFIG = Path(__file__).with_name("config.json")


def merged_checkpoint(config):
    import torch

    revisions = "-".join(
        config[asset]["revision"] for asset in ("base", "target", "lightx2v")
    )
    return Path(torch.hub.get_dir()) / "wan-alpha" / revisions


def prepare_weights(config):
    from huggingface_hub import hf_hub_download, snapshot_download
    from wan.modules.model_dora_lightx2v import WanModel_dora_lightx2v

    base = snapshot_download(**config["base"])
    hf_hub_download(**config["target"], filename=config["decoder"])
    if mask := config.get("gaussian_mask"):
        hf_hub_download(**config["target"], filename=mask["filename"])
    merged = merged_checkpoint(config)
    merged.parent.mkdir(parents=True, exist_ok=True)
    with merged.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if merged.is_dir():
            return
        dora = hf_hub_download(**config["target"], filename=config["dora"])
        lightx2v = hf_hub_download(**config["lightx2v"])
        model = WanModel_dora_lightx2v.from_pretrained(base, low_cpu_mem_usage=True)
        model.load_dora(dora, 1.0)
        model.load_lightx2v_lora(lightx2v)
        with TemporaryDirectory(dir=merged.parent) as work:
            checkpoint = Path(work) / "dit"
            model.save_pretrained(
                checkpoint, safe_serialization=True, max_shard_size="5GB"
            )
            checkpoint.rename(merged)


def composite_rgba(frame):
    import numpy as np

    foreground = frame[:, :, :3].astype(np.float32)
    alpha = frame[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(foreground * alpha + 127.0 * (1.0 - alpha), 0, 255).astype(np.uint8)


def save_outputs(foreground, alpha, output, fps):
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.utils import make_grid

    def pixels(frame):
        grid = make_grid(frame[None].clamp(-1, 1), normalize=True, value_range=(-1, 1))
        return grid.mul(255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    previews = []
    with ZipFile(output.with_suffix(".rgba_frames.zip"), "w") as archive:
        for index, (rgb, mask) in enumerate(zip(foreground.unbind(1), alpha.unbind(1))):
            opacity = pixels(mask).mean(axis=2, keepdims=True).astype(np.uint8)
            frame = np.concatenate((pixels(rgb), opacity), axis=2)
            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer, format="PNG")
            archive.writestr(f"img_{index:03d}.png", buffer.getvalue())
            previews.append(composite_rgba(frame))
    write_video(previews, output, fps)


def generate(config, requests):
    import torch
    import torch.distributed as dist
    from huggingface_hub import hf_hub_download, snapshot_download
    from wan import WanT2V_dora_lightx2v
    from wan.configs import WAN_CONFIGS
    from xfuser.core.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    init_distributed_environment(rank=rank, world_size=world_size)
    initialize_model_parallel(
        sequence_parallel_degree=world_size, ring_degree=1, ulysses_degree=world_size
    )
    pipe = WanT2V_dora_lightx2v(
        config=WAN_CONFIGS["t2v-14B"],
        checkpoint_dir=snapshot_download(**config["base"], local_files_only=True),
        vae_lora_checkpoint=hf_hub_download(
            **config["target"], filename=config["decoder"], local_files_only=True
        ),
        merged_dit_path=str(merged_checkpoint(config)),
        device_id=device,
        rank=rank,
        t5_fsdp=True,
        dit_fsdp=True,
        use_usp=True,
    )
    sample = pipe.generate
    if mask := config.get("gaussian_mask"):
        mask_file = hf_hub_download(
            **config["target"], filename=mask["filename"], local_files_only=True
        )
        gaussian = torch.load(mask_file, weights_only=True, map_location="cpu").to(
            pipe.device, dtype=torch.bfloat16
        )
        sample = partial(pipe.generate_mask, mask["alpha_shift_mean"], gaussian)

    for row in requests:
        video = sample(row["prompt"], seed=row["seed"], **config["sampling"])
        if rank == 0:
            save_outputs(*video, output=Path(row["output"]), fps=config["fps"])
        dist.barrier()
    dist.destroy_process_group()


def main(config_path=CONFIG):
    config = json.loads(config_path.read_text())
    if sys.argv[1:] == ["--prepare"]:
        prepare_weights(config)
        return
    generate(config, read_requests(__doc__))


if __name__ == "__main__":
    main()
