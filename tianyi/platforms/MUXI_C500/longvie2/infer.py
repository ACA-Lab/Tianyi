"""Run LongVie2 with the C500 FlashAttention kernel in the Wan blocks."""

import os

import diffusers
import transformers

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
    # DiffSynth calls the MACA kernel directly. Keep the encoders on PyTorch.
    diffusers.utils.import_utils._flash_attn_available = False
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.longvie2.infer import main

    main()
