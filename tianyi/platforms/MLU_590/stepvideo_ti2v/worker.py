"""Run the tensor-parallel DiT and the local text and VAE service."""

import json
import os
import sys
import threading
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tianyi.platforms.MLU_590.precision import set_precision

from . import rendezvous
from .infer import CONFIG


def start_api(checkpoint):
    from api.call_remote_server import RemoteServer
    from werkzeug.serving import make_server

    server = RemoteServer(
        SimpleNamespace(
            model_dir=checkpoint,
            vae_dir="vae",
            llm_dir="step_llm",
            clip_dir="hunyuan_clip",
        )
    )
    # Image encoding keeps a separate RNG stream across requests.
    server.vae_pipeline.api_rng = torch.mlu.get_rng_state(3)
    http = make_server("127.0.0.1", 8080, server.app, threaded=False)

    @server.app.before_request
    def bind_device():
        torch.mlu.set_device(3)

    @server.app.after_request
    def finish(response):
        if response.status_code == 200:
            torch.mlu.synchronize(3)
        return response

    def serve():
        torch.mlu.set_device(3)
        set_precision()
        http.serve_forever()

    threading.Thread(target=serve, daemon=True).start()
    return http


def generate(batch, checkpoint, rank):
    from stepvideo.diffusion.video_pipeline import StepVideoPipeline
    from stepvideo.utils import setup_seed
    from xfuser.core.distributed.parallel_state import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from xfuser.model_executor.models.customized.step_video_t2v.tp_applicator import (
        TensorParallelApplicator,
    )

    requests = json.loads(Path(batch).read_text())
    sampling = json.loads(CONFIG.read_text())["sampling"]
    setup_seed(42)
    with TemporaryDirectory() as directory:
        pipeline = StepVideoPipeline.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            save_path=directory,
            name_suffix="native",
        ).to(device="cpu")
        parallel = TensorParallelApplicator(
            get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
        )
        parallel.apply_to_model(pipeline.transformer)
        device = torch.device("mlu", rank)
        pipeline.transformer.to(device)
        for index, row in enumerate(requests):
            rendezvous.begin(index)
            setup_seed(row["seed"])
            pipeline.transformer.to(device)
            name = f"{index:05d}"
            pipeline(
                prompt=row["prompt"],
                first_image=row["image"],
                output_file_name=name,
                **sampling,
            )
            if rank == 0:
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                move(Path(directory) / f"{name}-native.mp4", output)
            rendezvous.wait("export")


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.mlu.set_device(rank)
    set_precision()
    for dependency in ("xformers", "transformer_engine", "deepspeed"):
        sys.modules[dependency] = None
    from stepvideo.parallel import initialize_parall_group

    batch, checkpoint = sys.argv[1:]
    initialize_parall_group(ring_degree=1, ulysses_degree=1, tensor_parallel_degree=4)
    server = start_api(checkpoint) if rank == 3 else None
    try:
        rendezvous.begin("init")
        rendezvous.wait("startup")
        generate(batch, checkpoint, rank)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
