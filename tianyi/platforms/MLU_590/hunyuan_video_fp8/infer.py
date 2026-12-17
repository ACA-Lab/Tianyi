"""Generate 720p HunyuanVideo FP8 clips on two MLU590 cards."""

import os
import sys

import torch

from tianyi.models.hunyuan_video_fp8.infer import CHECKPOINT_DIR, main
from tianyi.platforms.MLU_590.hunyuan_video import enable_checkpoint_loading
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.video_patch import initial_noise


def prepare(root):
    from hyvideo.diffusion.pipelines import pipeline_hunyuan_video

    model = root / CHECKPOINT_DIR
    weights = model / "transformers"
    enable_checkpoint_loading(
        {
            weights
            / "mp_rank_00_model_states_fp8.pt": "99fbade8af80b5233194e4e8afcaa3ca68a412fce6403a440f962a432fc18a9c",
            weights
            / "mp_rank_00_model_states_fp8_map.pt": "9dd948e1717718f93ad5c23cbb32fe5fe14516c7acbe8b39b63cac2a7ab575cd",
            model
            / "vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
        }
    )
    pipeline_hunyuan_video.randn_tensor = initial_noise


if __name__ == "__main__":
    sys.modules.update(
        dict.fromkeys(("flash_attn", "deepspeed", "transformer_engine", "xformers"))
    )
    torch.mlu.set_device(int(os.environ["LOCAL_RANK"]))
    set_precision()
    main(prepare=prepare, device="mlu")
