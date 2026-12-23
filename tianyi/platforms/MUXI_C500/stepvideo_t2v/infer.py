"""Generate StepVideo T2V clips on a single MetaX C500."""

import json
import subprocess
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from stepvideo.diffusion.video_pipeline import StepVideoPipeline
from stepvideo.utils import setup_seed

from tianyi.models.stepvideo_runner import wait_for_api
from tianyi.models.stepvideo_t2v.infer import CONFIG
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from .denoiser import first_step, place, setup


class Pipeline(StepVideoPipeline):
    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        num_frames,
        dtype,
        device,
        generator,
        latents,
    ):
        # Use the default device generator seed for the initial draw.
        latents = super().prepare_latents(
            batch_size,
            num_channels_latents,
            height,
            width,
            num_frames,
            dtype,
            device,
            generator,
            latents,
        )
        values = normal(generator.initial_seed(), latents.numel())
        return torch.from_numpy(values).view_as(latents).to(latents)


def generate(requests, checkpoint, sampling):
    with TemporaryDirectory() as directory:
        pipeline = Pipeline.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            save_path=directory,
            name_suffix="c500",
        ).to(device="cpu")
        pipeline.setup_api(vae_url="127.0.0.1", caption_url="127.0.0.1")
        setup(pipeline.transformer)
        for request in requests:
            setup_seed(request["seed"])
            place(pipeline.transformer)
            with first_step(pipeline.transformer):
                pipeline(
                    prompt=request["prompt"],
                    output_file_name="clip",
                    generator=torch.Generator(device="cuda"),
                    **sampling,
                )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            move(Path(directory) / "clip-c500.mp4", output)


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    spec = config["checkpoint"]
    spec["allow_patterns"] = [
        p for p in spec["allow_patterns"] if not p.startswith("lib/")
    ]
    checkpoint = snapshot_download(**spec)
    server = subprocess.Popen(
        [
            sys.executable,
            "/opt/tianyi/stepvideo-t2v/api/call_remote_server.py",
            "--model_dir",
            checkpoint,
        ]
    )
    try:
        wait_for_api(server)
        generate(requests, checkpoint, config["sampling"])
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
