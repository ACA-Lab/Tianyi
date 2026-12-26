"""Generate Gf_style2 illustrations with DPM++ SDE Karras on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.realvis_xl_v3_0.infer import RealVisScheduler, generate

if __name__ == "__main__":
    load = partial(load_sd15_single_file, scheduler_class=RealVisScheduler)
    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)
