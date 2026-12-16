"""Set precision in the LightX2V worker that generates each clip."""

import runpy

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    runpy.run_module("lightx2v.infer", run_name="__main__")
