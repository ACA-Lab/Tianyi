"""Generate video with the Boreal-HL v1 HunyuanVideo adapter on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.boreal_hl_v1.infer import configure_boreal
from tianyi.models.hunyuan_native import generate_lora_clips
from tianyi.platforms.MLU_590.hunyuan_video import enable_checkpoint_loading
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/boreal_hl_v1/config.json"


def prepare(base, adapter):
    model = base / "hunyuan-video-t2v-720p"
    enable_checkpoint_loading(
        {
            model
            / "transformers/mp_rank_00_model_states.pt": "00f4be6dcdc12c9f9a0a412a1000a4ace857c384f2834e6a23b78e3e5d7cac6a",
            model
            / "vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
            adapter: "657972c09d107e6ed41835c23a7e26e005064b2cf071985ce8ac4d8df2d04465",
        }
    )
    set_precision()


def fuse(transformer, adapter):
    # The native output projection stays in FP32 during BF16 denoising.
    fp32 = {"final_layer.linear.weight", "final_layer.linear.bias"}
    for name, param in transformer.named_parameters():
        dtype = torch.float32 if name in fp32 else torch.bfloat16
        if param.dtype != dtype:
            raise ValueError(f"Unexpected Boreal-HL dtype for {name}: {param.dtype}")
    configure_boreal(transformer, adapter)


def main():
    sys.modules["deepspeed"] = None
    sys.modules["flash_attn"] = None
    sys.modules["transformer_engine"] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    generate_lora_clips(
        CONFIG, __doc__, fuse, device=torch.device("mlu:0"), prepare=prepare
    )


if __name__ == "__main__":
    main()
