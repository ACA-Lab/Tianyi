"""Generate images with the Heartsync FLUX.1-dev LoRA on MLU590."""

import sys
from functools import wraps
from pathlib import Path

from diffusers.utils import import_utils

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fp16 import load_pipeline as load_flux


def load_pipeline(config):
    import_utils._xformers_available = False
    sys.modules["transformer_engine"] = None
    adapter = config["lora"]
    options = {
        "lora": {
            "repo_id": adapter["repo_id"],
            "revision": adapter["revision"],
            "filename": adapter["weight_name"],
        },
        "adapter_name": adapter["adapter_name"],
        "adapter_scale": adapter["weight"],
        "upcast_vae": True,
    }
    pipe = load_flux(options, cpu_offload=False)
    encode_prompt = pipe.encode_prompt

    @wraps(encode_prompt)
    def encode(*args, **kwargs):
        prompt, pooled, text_ids = encode_prompt(*args, **kwargs)
        dtype = pipe.transformer.dtype
        return prompt.to(dtype), pooled.to(dtype), text_ids.to(dtype)

    # The T5 loader keeps its output projections in FP32.
    pipe.encode_prompt = encode
    return pipe


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/heartsync_flux_lora/config.json"
    )
    run_cli(load_pipeline, config, __doc__)
