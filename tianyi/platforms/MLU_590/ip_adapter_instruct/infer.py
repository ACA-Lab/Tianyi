"""Edit images with IP-Adapter-Instruct SDXL on one MLU590."""

import sys
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import patch_first_draw


def load_pipeline(config):
    from tianyi.models.ip_adapter_instruct.infer import load_pipeline as load_adapter

    adapter = load_adapter(config, device="mlu")
    decoder = adapter.pipe.vae.decoder

    # The SDXL decoder keeps its middle block in FP16 when upcasting the VAE.
    def match_up_block_dtype(module, inputs, output):
        return output.to(next(decoder.up_blocks[0].parameters()).dtype)

    decoder.mid_block.register_forward_hook(match_up_block_dtype)
    return adapter


def edit(adapter, request, sampling):
    from tianyi.models.ip_adapter_instruct.infer import edit as run_edit

    with patch_first_draw(adapter.pipe):
        run_edit(adapter, request, sampling)


if __name__ == "__main__":
    sys.modules["peft"] = None
    prepare_runtime()
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    import_utils._peft_available = False
    config = Path(__file__).resolve().parents[3] / "models/ip_adapter_instruct"
    run_cli(load_pipeline, edit, config / "config.json", __doc__)
