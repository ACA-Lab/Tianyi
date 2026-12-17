"""Generate HunyuanVideo Cartoon LoRA clips on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.hunyuan_cartoon_lora.infer import fuse_cartoon
from tianyi.models.hunyuan_native import generate_lora_clips
from tianyi.platforms.MLU_590.hunyuan_video import enable_checkpoint_loading
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.video_patch import initial_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/hunyuan_cartoon_lora/config.json"


def prepare(base, adapter):
    model = base / "hunyuan-video-t2v-720p"
    enable_checkpoint_loading(
        {
            model
            / "transformers/mp_rank_00_model_states.pt": "00f4be6dcdc12c9f9a0a412a1000a4ace857c384f2834e6a23b78e3e5d7cac6a",
            model
            / "vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
            adapter: "dfb7ffeca33e7072b57384a8d13f85659e0e71150b8858e88bd13a2040f3bc7b",
        }
    )
    set_precision()


def configure(transformer, adapter):
    # Import after the native sampler resolves its checkpoint paths.
    from hyvideo.diffusion.pipelines import pipeline_hunyuan_video

    pipeline_hunyuan_video.randn_tensor = initial_noise
    fuse_cartoon(transformer, adapter)


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    generate_lora_clips(
        CONFIG, __doc__, configure, device=torch.device("mlu:0"), prepare=prepare
    )
