"""Generate videos with AnimateLCM on one MLU590."""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/animate_lcm/config.json"


def load_pipeline(config):
    from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
    from peft.tuners.lora import model as lora_backend

    lora_backend.is_bnb_available = lora_backend.is_bnb_4bit_available = lambda: False
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    motion = MotionAdapter.from_pretrained(
        snapshot_download(**config["motion"]), **options
    )
    pipe = AnimateDiffPipeline.from_pretrained(
        snapshot_download(**config["base"]), motion_adapter=motion, **options
    )
    pipe.scheduler = LCMScheduler.from_config(
        pipe.scheduler.config, **config["scheduler_options"]
    )
    lora = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(lora.parent),
        weight_name=lora.name,
        adapter_name=config["adapter_name"],
        local_files_only=True,
    )
    pipe.set_adapters([config["adapter_name"]], [config["adapter_scale"]])
    pipe.enable_vae_slicing()
    return pipe.to("mlu:0")


def main():
    requests = read_requests(__doc__)
    for backend in ("deepspeed", "flash_attn", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(8)
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config)
    for request in requests:
        generator = torch.Generator(device="cpu").manual_seed(request["seed"])
        torch.mlu.empty_cache()
        frames = pipe(
            prompt=request["prompt"],
            generator=generator,
            output_type="pil",
            decode_chunk_size=config["sampling"]["num_frames"],
            **config["sampling"],
        ).frames[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, output, config["fps"])


if __name__ == "__main__":
    main()
