"""Generate videos with LightX2V's DMD2 scheduler and distilled Wan weights."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from lightx2v import LightX2VPipeline

from tianyi.models.video_diffusion import read_requests


def generate(
    config_path,
    *,
    save_video=None,
    sampling_overrides=None,
    rms_norm_type=None,
    rope_type=None,
):
    config = json.loads(config_path.read_text())
    image_conditioned = config["pipeline"]["task"] == "i2v"
    requests = read_requests(__doc__, image_conditioned=image_conditioned)
    root = Path(snapshot_download(**config["checkpoint"])) / config.get("subfolder", "")
    denoisers = {
        name: hf_hub_download(**spec)
        for name, spec in config.get("denoisers", {}).items()
    }
    pipe = LightX2VPipeline(model_path=str(root), **config["pipeline"], **denoisers)
    pipe.enable_offload(**config["offload"])
    if "loras" in config:
        adapters = [
            dict(item["settings"], path=hf_hub_download(**item["checkpoint"]))
            for item in config["loras"]
        ]
        pipe.enable_lora(adapters)
    if "denoiser" in config:
        pipe.startup_config["dit_original_ckpt"] = str(root / config["denoiser"])
    if rms_norm_type is not None:
        pipe.startup_config["rms_norm_type"] = rms_norm_type
    sampling = {**config["sampling"], **(sampling_overrides or {})}
    if rope_type is not None:
        sampling["rope_type"] = rope_type
    pipe.create_generator(**sampling)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        inputs = {"image_path": str(request["image"])} if image_conditioned else {}
        # The native scheduler seeds the generator only when it creates one.
        pipe.runner.scheduler.generator = None
        if save_video is None:
            inputs["save_result_path"] = str(output)
        else:
            inputs["return_result_tensor"] = True
        result = pipe.generate(prompt=request["prompt"], seed=request["seed"], **inputs)
        if save_video is not None:
            save_video(result["video"], output)
