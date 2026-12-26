"""Generate HunyuanVideo Cartoon LoRA clips on MLU590."""

from pathlib import Path

from tianyi.models.hunyuan_cartoon_lora.infer import fuse_cartoon
from tianyi.platforms.MLU_590.hunyuan_video import run_lora

ADAPTER_SHA = "dfb7ffeca33e7072b57384a8d13f85659e0e71150b8858e88bd13a2040f3bc7b"
CONFIG = Path(__file__).resolve().parents[3] / "models/hunyuan_cartoon_lora/config.json"

if __name__ == "__main__":
    run_lora(CONFIG, __doc__, fuse_cartoon, ADAPTER_SHA)
