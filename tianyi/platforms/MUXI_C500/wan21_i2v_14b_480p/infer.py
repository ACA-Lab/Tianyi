"""Animate an image with Wan2.1 I2V 14B 480P on C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLWan

from tianyi.models import wan_image_to_video
from tianyi.models.wan21_i2v_14b_480p import infer
from tianyi.models.wan_image_to_video import load_pipeline


def load_c500_pipeline(config):
    pipe = load_pipeline(config)
    checkpoint = config["checkpoint"]
    cpu_encoder = AutoencoderKLWan.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    ).encoder
    encode = pipe.vae.encoder.forward

    def encode_chunk(x, feat_cache, feat_idx):
        if x.size(2) != 1:
            return encode(x, feat_cache=feat_cache, feat_idx=feat_idx)

        # The first frame initializes the causal cache for the four-frame chunks.
        first = cpu_encoder(
            x.cpu().contiguous(), feat_cache=feat_cache, feat_idx=feat_idx
        )
        for index, state in enumerate(feat_cache):
            if torch.is_tensor(state):
                feat_cache[index] = state.to(x.device)
        return first.to(x.device)

    pipe.vae.encoder.forward = encode_chunk
    return pipe


if __name__ == "__main__":
    with patch.object(wan_image_to_video, "load_pipeline", load_c500_pipeline):
        wan_image_to_video.run_cli(
            Path(infer.__file__).with_name("config.json"), __doc__
        )
