"""Render and judge the frozen HY-Motion SSAE clips on MetaX C500."""

import os

from transformers import utils
from transformers.utils import import_utils


def has_external_flash_attention():
    # Use PyTorch SDPA, as in the archived SSAE evaluation.
    return False


if __name__ == "__main__":
    utils.is_flash_attn_2_available = has_external_flash_attention
    import_utils.is_flash_attn_2_available = has_external_flash_attention
    from evaluation.hy_motion_ssae.score import main

    os.environ["TMPDIR"] = "/outputs"
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    os.environ["HY_MOTION_ROOT"] = "/opt/tianyi/hy-motion"
    os.environ["NODE_PATH"] = "/opt/tianyi/hy-render/node_modules"
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/tianyi/hy-render/browsers"
    os.environ["PATH"] = (
        "/opt/tianyi/hy-render/bin:/opt/tianyi/ffmpeg44/bin:" + os.environ["PATH"]
    )
    main()
