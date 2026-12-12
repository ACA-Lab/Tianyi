"""Use the native 720p I2V sampler with MLU FlashAttention 2."""

from pathlib import Path

from tianyi.models.hunyuan_video15_720p_i2v.infer import main

if __name__ == "__main__":
    main(Path("/opt/tianyi/hunyuan-video15-i2v"))
