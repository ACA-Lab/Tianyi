"""Generate images with the Z-Image Distilled Lucis LoRA on MLU590."""

import sys
import warnings
from pathlib import Path


def load_pipeline(config):
    import torch
    from diffusers import ZImagePipeline
    from huggingface_hub import hf_hub_download, snapshot_download

    from tianyi.platforms.MLU_590.precision import set_precision
    from tianyi.platforms.MLU_590.z_image_rope import install

    torch.set_num_threads(8)
    set_precision()
    install()
    base = snapshot_download(**config["base"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lucis_v3"
    )
    pipe.set_adapters(["lucis_v3"], adapter_weights=[1.0])
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe


def main():
    for optional in ("bitsandbytes", "transformer_engine", "xformers"):
        sys.modules[optional] = None
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")

    from tianyi.models.text_to_image import run_cli

    config = (
        Path(__file__).resolve().parents[3]
        / "models/z_image_distilled_lucis/config.json"
    )
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
