"""Generate video from the Diffusers-format LingBot World V2 checkpoint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.lingbot_world import init_workers
from tianyi.models.lingbot_world_v2 import generate_batch
from tianyi.models.video_diffusion import read_requests


def transformer_layout(snapshot, directory):
    source = Path(snapshot) / "transformer"
    index_name = "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads((source / index_name).read_text())
    # The archived native loader reads its task config and the Diffusers shards.
    for name in [index_name, *sorted(set(index["weight_map"].values()))]:
        (directory / name).symlink_to(source / name)


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    import torch.distributed as dist
    from huggingface_hub import snapshot_download

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    snapshot = snapshot_download(**recipe["checkpoint"])
    assets = snapshot_download(**recipe["native_assets"])
    rank, local_rank = init_workers()
    with TemporaryDirectory(prefix="lingbot-v2-transformer-") as folder:
        transformer_layout(snapshot, Path(folder))
        generate_batch(
            requests,
            folder,
            recipe,
            rank,
            local_rank,
            offload_model=False,
            assets_dir=assets,
            t5_fsdp=False,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
