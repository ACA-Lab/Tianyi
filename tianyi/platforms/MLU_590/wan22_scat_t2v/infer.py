"""Generate video with Wan 2.2 ScatMaster V2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    import torch
    from diffusers import UniPCMultistepScheduler, WanPipeline
    from huggingface_hub import hf_hub_download, snapshot_download

    set_precision()
    torch.set_num_threads(4)
    base = snapshot_download(**config["checkpoint"])
    pipe = WanPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=config["flow_shift"]
    )
    high = Path(hf_hub_download(**config["high_adapter"]))
    low = Path(hf_hub_download(**config["low_adapter"]))
    pipe.load_lora_weights(str(high.parent), weight_name=high.name, adapter_name="high")
    pipe.load_lora_weights(
        str(low.parent),
        weight_name=low.name,
        adapter_name="low",
        load_into_transformer_2=True,
    )
    pipe.transformer.set_adapters("high", 1.0)
    pipe.transformer_2.set_adapters("low", 1.0)
    return pipe


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import export_to_video

    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
        offload_device="mlu:0",
    )
