"""Generate images with Yayoi Mix v2.8 beta."""

from functools import partial
from pathlib import Path

from tianyi.models.realvis_xl_v3_0.infer import RealVisScheduler, generate
from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def main(device="cuda:0"):
    load = partial(
        load_embedded_single_file,
        scheduler_class=RealVisScheduler,
        upcast_vae=False,
        device=device,
    )
    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)


if __name__ == "__main__":
    main()
