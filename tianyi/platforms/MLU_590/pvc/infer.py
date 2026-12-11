"""Generate PVC v2 illustrations on MLU590."""

import sys

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    for optional in ("apex", "bitsandbytes"):
        sys.modules[optional] = None
    run("pvc", __doc__, generator_device="cpu")
