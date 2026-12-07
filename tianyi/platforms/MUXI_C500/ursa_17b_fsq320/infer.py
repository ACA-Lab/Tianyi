"""Generate video with URSA-1.7B-FSQ320 on MetaX C500."""

from pathlib import Path

import numpy as np
import torch
from diffusers.utils import import_utils
from transformers import utils as transformers_utils

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MUXI_C500._philox import philox_words


def cuda_initial_indices(seed, shape, codebook_size):
    # The A100 launch uses the first uint32 word of each Philox subsequence.
    words, _ = philox_words(seed, 0, int(np.prod(shape)))
    return (words % codebook_size).astype(np.int64).reshape(shape)


def load_pipeline(config):
    from tianyi.models.ursa import load_ursa

    pipe = load_ursa(config)
    prepare = pipe.prepare_latents

    def prepare_latents(**kwargs):
        # Keep MACA's native generator advance before replacing the first draw.
        native = prepare(**kwargs)
        seed = kwargs["generator"].initial_seed()
        indices = cuda_initial_indices(seed, native.shape, pipe.scheduler.codebook_size)
        return native.copy_(torch.from_numpy(indices).to(native.device))

    pipe.prepare_latents = prepare_latents
    return pipe


def flash_attention_unavailable():
    return False


def main():
    # Only URSA's native GQA uses the MetaX FlashAttention extension.
    import_utils._flash_attn_available = False
    transformers_utils.is_flash_attn_2_available = flash_attention_unavailable
    transformers_utils.import_utils.is_flash_attn_2_available = (
        flash_attention_unavailable
    )
    config = Path(__file__).resolve().parents[3] / "models/ursa_17b_fsq320/config.json"
    run_cli(load_pipeline, config)


if __name__ == "__main__":
    main()
