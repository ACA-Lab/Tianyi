"""Generate video with the Boreal-HL adapter and HunyuanVideo's packed SDPA."""

from functools import partial
from pathlib import Path

from tianyi.models.hunyuan_native import fuse_ab_adapter, generate_lora_clips


def configure_boreal(transformer, adapter):
    from hyvideo.modules import models

    models.attention = partial(models.attention, mode="torch")
    fuse_ab_adapter(transformer, adapter, prefix="transformer.", strength=0.6)


if __name__ == "__main__":
    generate_lora_clips(
        Path(__file__).with_name("config.json"), __doc__, configure_boreal
    )
