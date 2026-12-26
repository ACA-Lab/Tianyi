"""Generate HunyuanVideo clips with the HYVReward HPS adapter on MLU590."""

import sys

import torch

from tianyi.models.hyv_reward.infer import VIDEO_DIRECTORY, main
from tianyi.platforms.MLU_590.hunyuan_video import enable_checkpoint_loading
from tianyi.platforms.MLU_590.precision import set_precision


def prepare(root, adapter):
    model = root / VIDEO_DIRECTORY
    weights = model / "transformers"
    enable_checkpoint_loading(
        {
            weights
            / "mp_rank_00_model_states_fp8.pt": "99fbade8af80b5233194e4e8afcaa3ca68a412fce6403a440f962a432fc18a9c",
            weights
            / "mp_rank_00_model_states_fp8_map.pt": "9dd948e1717718f93ad5c23cbb32fe5fe14516c7acbe8b39b63cac2a7ab575cd",
            model
            / "vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
            adapter: "2344bac0c541d9453bdbb030daa54b8a9f7521b1a2b6381308c04c0adde64ef6",
        }
    )
    set_precision()


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    sys.modules["flash_attn"] = None
    sys.modules["transformer_engine"] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    main(device=torch.device("mlu:0"), variant="HPS", prepare=prepare)
