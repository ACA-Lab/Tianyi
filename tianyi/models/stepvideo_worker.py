"""Generate the StepVideo request batch with the author's tensor-parallel path."""

import json
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from stepvideo.diffusion.video_pipeline import StepVideoPipeline
from stepvideo.parallel import get_parallel_group, initialize_parall_group
from stepvideo.utils import setup_seed
from xfuser.core.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)


def generate(config_path, parallel_type):
    batch, checkpoint = sys.argv[1:]
    requests = json.loads(Path(batch).read_text())
    sampling = json.loads(config_path.read_text())["sampling"]
    initialize_parall_group(ring_degree=1, ulysses_degree=1, tensor_parallel_degree=4)
    rank = get_parallel_group().local_rank
    device = torch.device(f"cuda:{rank}")
    with TemporaryDirectory() as directory:
        pipeline = StepVideoPipeline.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            save_path=directory,
            name_suffix="native",
        ).to(device="cpu")
        parallel = parallel_type(
            get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
        )
        parallel.apply_to_model(pipeline.transformer)
        pipeline.setup_api(vae_url="127.0.0.1", caption_url="127.0.0.1")

        for index, row in enumerate(requests):
            setup_seed(row["seed"])
            pipeline.transformer.to(device)
            name = f"{index:05d}"
            condition = {"first_image": row["image"]} if "image" in row else {}
            pipeline(
                prompt=row["prompt"], output_file_name=name, **condition, **sampling
            )
            if rank == 0:
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                move(Path(directory) / f"{name}-native.mp4", output)
            dist.barrier()
    dist.destroy_process_group()
