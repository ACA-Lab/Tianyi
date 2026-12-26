"""Generate SD3.5 images conditioned on the InstantX reference image."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    from models.transformer_sd3 import SD3Transformer2DModel
    from pipeline_stable_diffusion_3_ipa import StableDiffusion3Pipeline

    torch.set_num_threads(4)
    base = download_files(**config["base"])
    adapter = Path(snapshot_download(**config["adapter"]))
    encoder = snapshot_download(**config["image_encoder"])
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    transformer = SD3Transformer2DModel.from_pretrained(
        base, subfolder="transformer", **options
    )
    pipe = StableDiffusion3Pipeline.from_pretrained(
        base, transformer=transformer, **options
    ).to(device)
    pipe.init_ipadapter(
        ip_adapter_path=str(adapter / "ip-adapter.bin"),
        image_encoder_path=encoder,
        nb_token=64,
    )
    with Image.open(adapter / "assets/1.jpg") as image:
        reference = image.convert("RGB")
    return pipe, reference


def generate(pipeline, prompt, *, seed, generator_device="cuda", **sampling):
    pipe, reference = pipeline
    generator = torch.Generator(generator_device).manual_seed(seed)
    with torch.inference_mode():
        return pipe(
            prompt=prompt, clip_image=reference, generator=generator, **sampling
        ).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
