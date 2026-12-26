"""Generate two-stage LTX-Video 0.9.7 Distilled clips on MetaX C500."""

import json
from pathlib import Path

from diffusers.utils import import_utils as diffusers_imports
from transformers import utils
from transformers.utils import import_utils

from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MUXI_C500.ltx_video_097_distilled.projection import (
    configure_first_step,
    configure_text_encoder,
)


def main():
    requests = read_requests(__doc__)
    # Select PyTorch attention before Diffusers imports the LTX pipelines.
    import_utils.is_flash_attn_2_available = lambda: False
    utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available
    diffusers_imports.is_flash_attn_available = lambda: False

    from tianyi.models.ltx_spatial_upsample import generate_video, load_pipelines
    from tianyi.models.ltx_video_097_distilled import infer

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe, upscaler = load_pipelines(config)
    configure_text_encoder(pipe.text_encoder)
    for request in requests:
        configure_first_step(pipe.transformer)
        frames = generate_video(pipe, upscaler, request, config)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, str(output), config["fps"])


if __name__ == "__main__":
    main()
