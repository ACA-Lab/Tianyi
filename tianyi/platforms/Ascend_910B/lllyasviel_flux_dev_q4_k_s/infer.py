from functools import partial

from tianyi.platforms.Ascend_910B.comfy_flux import load_gguf, render_with_rms_norm
from tianyi.platforms.Ascend_910B.comfy_sd import main

if __name__ == "__main__":
    loader = partial(load_gguf, cast_unquantized=True)
    main("lllyasviel_flux_dev_q4_k_s", partial(render_with_rms_norm, loader=loader))
