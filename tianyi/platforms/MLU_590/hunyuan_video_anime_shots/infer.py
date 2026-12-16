"""Sample AnimeShots videos with the native HunyuanVideo sampler on MLU590."""

import sys
from functools import partial

import torch

from tianyi.models.hunyuan_video_anime_shots.checkpoint import prepare_checkpoint
from tianyi.models.hunyuan_video_anime_shots.infer import load_model, main
from tianyi.platforms.MLU_590.hunyuan_video import enable_checkpoint_loading
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.video_patch import initial_noise, patch_embedding

CHECKPOINT_HASHES = {
    "transformers/mp_rank_00_model_states.pt": "00f4be6dcdc12c9f9a0a412a1000a4ace857c384f2834e6a23b78e3e5d7cac6a",
    "vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
}


def load_sampler(config):
    root = prepare_checkpoint(config)
    base = root / "hunyuan-video-t2v-720p"
    enable_checkpoint_loading(
        {base / key: digest for key, digest in CHECKPOINT_HASHES.items()}
    )
    sampler = load_model(config, device=torch.device("mlu:0"), base=root)
    from hyvideo.diffusion.pipelines import pipeline_hunyuan_video

    pipeline_hunyuan_video.randn_tensor = initial_noise
    projection = sampler.model.img_in.proj
    projection.forward = partial(patch_embedding, projection)
    return sampler


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    set_precision()
    main(load_sampler)
