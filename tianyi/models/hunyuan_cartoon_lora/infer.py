"""Sample clips with the rank-64 HunyuanVideo Cartoon LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.hunyuan_native import fuse_ab_adapter, generate_lora_clips

if __name__ == "__main__":
    fuse_cartoon = partial(fuse_ab_adapter, prefix="diffusion_model.", strength=1.0)
    generate_lora_clips(Path(__file__).with_name("config.json"), __doc__, fuse_cartoon)
