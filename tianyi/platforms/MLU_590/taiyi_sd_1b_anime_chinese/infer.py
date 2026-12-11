"""Generate Taiyi anime illustrations on MLU590."""

import sys

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    for optional in ("apex", "bitsandbytes"):
        sys.modules[optional] = None
    run("taiyi_sd_1b_anime_chinese", __doc__, generator_device="cpu")
