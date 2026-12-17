"""Generate 80 × 80 anime faces with the author's JiT sampler on MLU590."""

import waifu_jit
from safetensors.torch import load_file

from tianyi.models.ruwwww_waifu_diffusion.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def load_weights(path, *, device):
    # Safetensors cannot load directly onto MLU. The notebook moves the model after loading.
    return load_file(path, device="cpu")


if __name__ == "__main__":
    set_precision()
    waifu_jit.load_file = load_weights
    main(device="mlu:0")
