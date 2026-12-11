"""Generate images with Playground v2 512px Base on MLU590."""

import sys

from diffusers.utils import import_utils

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    import_utils._xformers_available = False

    from diffusers import EulerAncestralDiscreteScheduler

    from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

    set_precision()
    run_pretrained(
        "playground_v2_512px_base", __doc__, scheduler=EulerAncestralDiscreteScheduler
    )


if __name__ == "__main__":
    main()
