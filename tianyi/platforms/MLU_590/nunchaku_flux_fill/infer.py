"""Edit an image with the native Nunchaku INT4 FLUX.1 Fill checkpoint."""

from functools import partial
from pathlib import Path

MODELS = Path(__file__).resolve().parents[3] / "models"


def load_pipeline(config):
    import torch
    from diffusers import AutoencoderKL, FluxFillPipeline
    from huggingface_hub import hf_hub_download, snapshot_download
    from nunchaku import NunchakuFluxTransformer2dModel
    from transformers import CLIPTextModel, T5EncoderModel

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    base = Path(
        snapshot_download(
            **config["base"],
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder*/*.json",
                "text_encoder*/*.safetensors",
                "tokenizer*/*",
                "vae/*.json",
                "vae/*.safetensors",
            ],
        )
    )
    weight = hf_hub_download(**config["transformer"])
    dtype = torch.bfloat16
    transformer = NunchakuFluxTransformer2dModel.from_pretrained(
        weight, device="mlu", torch_dtype=dtype
    )
    components = {
        name: cls.from_pretrained(
            base / name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        for name, cls in (
            ("text_encoder", CLIPTextModel),
            ("text_encoder_2", T5EncoderModel),
            ("vae", AutoencoderKL),
        )
    }
    return FluxFillPipeline.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=dtype,
        local_files_only=True,
        **components,
    ).to("mlu")


def main():
    import sys

    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.full_frame_inpainting import edit_full_frame
    from tianyi.models.image_to_image import run_cli

    run_cli(
        load_pipeline,
        partial(edit_full_frame, generator_device="mlu"),
        MODELS / "nunchaku_flux_fill" / "config.json",
        __doc__,
    )


if __name__ == "__main__":
    main()
