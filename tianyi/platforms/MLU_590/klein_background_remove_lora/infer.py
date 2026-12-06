"""Remove backgrounds with the FLUX.2 Klein 4B LoRA on MLU590."""

import sys
from pathlib import Path


def load_model(config):
    import torch
    import torch_mlu  # noqa: F401
    from diffusers import Flux2KleinPipeline

    pipeline = Flux2KleinPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    adapter = config["lora"]
    pipeline.load_lora_weights(
        adapter["repo_id"],
        revision=adapter["revision"],
        weight_name=adapter["weight_name"],
        adapter_name="target",
    )
    pipeline.set_adapters(["target"], adapter_weights=[1.0])
    return pipeline.to("mlu:0"), config["prompt_prefix"]


def main():
    sys.modules["transformer_engine"] = None
    from tianyi.models.flux2_klein.lora import edit
    from tianyi.models.image_to_image import run_cli

    config = (
        Path(__file__).resolve().parents[3]
        / "models/klein_background_remove_lora/config.json"
    )
    run_cli(load_model, edit, config, __doc__)


if __name__ == "__main__":
    main()
