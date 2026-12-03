"""Run the native SkyReels V1 inference workers with published checkpoints."""

import json
from pathlib import Path

from diffusers.utils import export_to_video, load_image
from huggingface_hub import snapshot_download
from skyreelsinfer import TaskType
from skyreelsinfer.offload import OffloadConfig
from skyreelsinfer.skyreels_video_infer import ModelPaths, SkyReelsVideoInfer

from tianyi.models.video_diffusion import read_requests


def generate(config_path, *, image_conditioned):
    requests = read_requests(__doc__, image_conditioned=image_conditioned)
    config = json.loads(config_path.read_text())
    base = snapshot_download(**config["base"])
    text_encoder = (
        snapshot_download(**config["text_encoder"]) if image_conditioned else base
    )
    predictor = SkyReelsVideoInfer(
        task_type=TaskType.I2V if image_conditioned else TaskType.T2V,
        paths=ModelPaths(snapshot_download(**config["checkpoint"]), base, text_encoder),
        quant_model=True,
        world_size=config["world_size"],
        is_offload=True,
        offload_config=OffloadConfig(
            high_cpu_memory=config["high_cpu_memory"], parameters_level=True
        ),
        enable_cfg_parallel=True,
    )
    for row in requests:
        inputs = dict(
            config["sampling"],
            prompt=config.get("prompt_prefix", "") + row["prompt"],
            seed=row["seed"],
        )
        if image_conditioned:
            inputs["image"] = load_image(str(row["image"]))
        frames = predictor.inference(inputs)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])
