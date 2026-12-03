"""Generate video with the native Wan2.2 high- and low-noise experts on five A100s."""

import gc
import json
import os
import tempfile
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def main():
    rows = read_requests(__doc__)
    import torch
    import torch.distributed as dist
    from huggingface_hub import snapshot_download
    from wan.configs import WAN_CONFIGS
    from wan.distributed.util import init_distributed_group
    from wan.text2video import WanT2V
    from wan.utils.utils import save_video

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    # Hub file locks allow the five workers to reuse one snapshot.
    checkpoint = snapshot_download(**config["checkpoint"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    init_distributed_group()
    for row in rows:
        # The high-noise expert is released at the switch to the low-noise expert.
        pipe = WanT2V(
            config=WAN_CONFIGS["t2v-A14B"],
            checkpoint_dir=checkpoint,
            device_id=local_rank,
            rank=rank,
            dit_fsdp=True,
            t5_cpu=True,
            use_sp=True,
        )
        video = pipe.generate(row["prompt"], seed=row["seed"], **config["sampling"])
        if rank == 0:
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                rendered = Path(tmp) / output.name
                save_video(
                    video[None],
                    str(rendered),
                    fps=config["fps"],
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                if not rendered.is_file() or not rendered.stat().st_size:
                    raise RuntimeError(f"Wan failed to encode {output}")
                rendered.replace(output)
        del pipe, video
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
