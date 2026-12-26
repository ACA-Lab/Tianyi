"""Generate HunyuanVideo clips with the HeyGen-6 Musubi LoRA on MLU590."""

from pathlib import Path

from tianyi.models.hunyuan_musubi_heygen_6.infer import fuse_musubi
from tianyi.platforms.MLU_590.hunyuan_musubi_heygen_6 import rounding
from tianyi.platforms.MLU_590.hunyuan_video import run_lora
from tianyi.platforms.MLU_590.video_patch import patch_embedding

ADAPTER_SHA = "12f66654970920391da2ed2650df12703040979679ad01c0a4722fc2d00ca247"
CONFIG = (
    Path(__file__).resolve().parents[3] / "models/hunyuan_musubi_heygen_6/config.json"
)


def configure(transformer, adapter):
    fuse_musubi(transformer, adapter)
    projection = transformer.img_in.proj

    # Keep the offload hooks around Conv3d.forward.
    def project(x, weight, bias):
        return patch_embedding(projection, x)

    projection._conv_forward = project
    rounding.install()


if __name__ == "__main__":
    run_lora(CONFIG, __doc__, configure, ADAPTER_SHA)
