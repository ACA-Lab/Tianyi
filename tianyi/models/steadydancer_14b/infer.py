"""Generate SteadyDancer videos from reference images and aligned pose frames."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

MODEL = "MCG-NJU/SteadyDancer-14B"
MODEL_REVISION = "e7f19c36d4f5bbe1462d9110f5dc3e26589ba334"
WAN_MODEL = "Wan-AI/Wan2.1-I2V-14B-720P"
WAN_REVISION = "8823af45fcc58a8aa999a54b04be9abc7d2aac98"
UMT5_MODEL = "Wan-AI/Wan2.1-T2V-14B"
UMT5_REVISION = "a064a6c71f5be440641209c07bf2a5ce7a2ff5e4"
WAN_FILES = (
    "Wan2.1_VAE.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    "models_t5_umt5-xxl-enc-bf16.pth",
)


def checkpoint(directory):
    model = Path(
        snapshot_download(
            MODEL,
            revision=MODEL_REVISION,
            allow_patterns=[
                "config.json",
                "diffusion_pytorch_model*",
                "xlm-roberta-large/*",
            ],
        )
    )
    wan = Path(
        snapshot_download(
            WAN_MODEL,
            revision=WAN_REVISION,
            allow_patterns=list(WAN_FILES),
        )
    )
    tokenizer = Path(
        snapshot_download(
            UMT5_MODEL,
            revision=UMT5_REVISION,
            allow_patterns=["google/umt5-xxl/*"],
        )
    )
    for name in ("config.json", "xlm-roberta-large"):
        (directory / name).symlink_to(model / name)
    for shard in model.glob("diffusion_pytorch_model*"):
        (directory / shard.name).symlink_to(shard)
    for name in WAN_FILES:
        (directory / name).symlink_to(wan / name)
    (directory / "google").symlink_to(tokenizer / "google")


def create_pipeline(weights, device, rank, *, distributed):
    from wan import WanI2VDancer
    from wan.configs import WAN_CONFIGS

    return WanI2VDancer(
        config=WAN_CONFIGS["i2v-14B"],
        checkpoint_dir=str(weights),
        device_id=device,
        rank=rank,
        t5_fsdp=distributed,
        dit_fsdp=distributed,
        use_usp=distributed,
        t5_cpu=False,
        st_cond_cfg=0.1,
        end_cond_cfg=0.4,
    )


def generate_sample(pipeline, row, rank, *, offload):
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.utils.utils import cache_video

    with Image.open(row["image"]) as source:
        image = source.convert("RGB")
    positive = load_poses(row["positive"], image.size)
    negative = load_poses(row["negative"], image.size)
    video = pipeline.generate(
        row["prompt"],
        image,
        img_x=image.copy(),
        img_c=positive[0],
        condition=positive,
        condition_null=negative,
        max_area=MAX_AREA_CONFIGS["832*480"],
        frame_num=81,
        shift=3.0,
        sample_solver="unipc",
        sampling_steps=40,
        guide_scale=5.0,
        condition_guide_scale=1.0,
        seed=row["seed"],
        offload_model=offload,
    )
    if rank == 0:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        if (
            cache_video(
                video[None], str(output), fps=WAN_CONFIGS["i2v-14B"].sample_fps, nrow=1
            )
            is None
        ):
            raise RuntimeError(f"Could not write {output}")


def generate_batch(rows, weights):
    import torch
    import torch.distributed as dist
    from xfuser.core.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    device = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    init_distributed_environment(rank=rank, world_size=dist.get_world_size())
    initialize_model_parallel(
        sequence_parallel_degree=4, ring_degree=1, ulysses_degree=4
    )
    pipeline = create_pipeline(weights, device, rank, distributed=True)
    for row in rows:
        generate_sample(pipeline, row, rank, offload=False)
        dist.barrier()
    dist.destroy_process_group()


def load_poses(directory, size):
    from PIL import Image

    frames = []
    for index in range(81):
        with Image.open(Path(directory) / f"{index:04d}.jpg") as image:
            frames.append(image.convert("RGB").resize(size, Image.Resampling.BICUBIC))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if "LOCAL_RANK" in os.environ:
        manifest = json.loads(args.manifest.read_text())
        generate_batch(manifest["samples"], manifest["weights"])
        return
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        weights = directory / "weights"
        weights.mkdir()
        checkpoint(weights)
        batch = directory / "batch.json"
        batch.write_text(
            json.dumps(
                {
                    "weights": str(weights),
                    "samples": json.loads(args.manifest.read_text()),
                }
            )
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=4",
                "-m",
                "tianyi.models.steadydancer_14b.infer",
                batch,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
