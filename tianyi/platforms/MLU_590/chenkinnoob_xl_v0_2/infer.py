"""Generate images with ChenkinNoob XL v0.2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/chenkinnoob_xl_v0_2/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401
    from huggingface_hub import snapshot_download

    from tianyi.models.stable_diffusion_xl import BASE_CONFIG
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    # The single-file checkpoint already contains both text encoders.
    base = {**BASE_CONFIG}
    base["allow_patterns"] = [
        name for name in base["allow_patterns"] if not name.endswith(".safetensors")
    ]
    base_config = snapshot_download(**base)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_sdxl(config, device="mlu:0", single_file_config=base_config)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
