"""Generate an image from a caption and reference face on MLU590."""

from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.synthetic_depth import initial_noise


def main():
    prepare_runtime()
    from diffusers import utils
    from diffusers.utils import import_utils

    # Optional training backends in the MLU image probe CUDA at import time.
    import_utils._xformers_available = False
    import_utils._peft_available = False
    utils.USE_PEFT_BACKEND = False
    from tianyi.models.controlnet_mediapipe_face.infer import generate, load_pipeline

    def sample(runtime, request, sampling):
        pipe, _ = runtime
        pipeline = import_module(type(pipe).__module__)
        draw = partial(initial_noise, pipeline.randn_tensor)
        with patch.object(pipeline, "randn_tensor", draw):
            generate(runtime, request, sampling)

    config = (
        Path(__file__).resolve().parents[3]
        / "models/controlnet_mediapipe_face/config.json"
    )
    run_cli(partial(load_pipeline, device="mlu:0"), sample, config, __doc__)


if __name__ == "__main__":
    main()
