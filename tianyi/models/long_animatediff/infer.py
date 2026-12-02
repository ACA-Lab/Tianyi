"""Generate 32-frame clips with the LongAnimateDiff motion checkpoint."""

from pathlib import Path

import torch
from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    base = Path(snapshot_download(**config["checkpoint"]))
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    adapter = MotionAdapter.from_single_file(
        hf_hub_download(**config["motion"]),
        config=snapshot_download(**config["motion_config"]),
        low_cpu_mem_usage=False,
        **options,
    )
    pipe = AnimateDiffPipeline.from_single_file(
        str(base / "v1-5-pruned-emaonly.safetensors"),
        motion_adapter=adapter,
        original_config_file=str(base / "v1-inference.yaml"),
        config=str(download_files(**config["pipeline_config"])),
        **options,
    )
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config,
        clip_sample=False,
        beta_schedule="linear",
        timestep_spacing="linspace",
        steps_offset=1,
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
