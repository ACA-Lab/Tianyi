"""Generate ReactiveGWM SF3 clips with BF16 model layers on MLU590."""

import subprocess
from pathlib import Path

from tianyi.models.reactivegwm_sf3.infer import download_source, main
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_source(source, work):
    package = download_source(source, work)
    patch = Path(__file__).with_name("dit.patch")
    subprocess.run(["patch", "--fuzz=0", "-p1", "-i", patch], cwd=package, check=True)
    return package


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", prepare_source=prepare_source)
