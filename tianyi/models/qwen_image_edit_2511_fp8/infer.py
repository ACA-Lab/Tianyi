"""Edit an image with the 1038lab FP8 checkpoint and Qwen's 2511 components."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import QwenImageEditPlusPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_encoder import load_encoder


def load_pipeline(config, *, device=None):
    weights = Path(hf_hub_download(**config["checkpoint"]))
    components = ("processor", "scheduler", "text_encoder", "tokenizer", "vae")
    base = Path(
        snapshot_download(
            **config["base"],
            allow_patterns=[
                "model_index.json",
                "transformer/config.json",
                *[f"{name}/*" for name in components],
            ],
        )
    )
    # The reference checkpoint has Diffusers tensor names and uses the 2511 transformer config.
    with TemporaryDirectory() as directory:
        view = Path(directory)
        for name in (*components, "model_index.json"):
            (view / name).symlink_to(base / name)
        (view / "transformer").mkdir()
        (view / "transformer/config.json").symlink_to(base / "transformer/config.json")
        (view / "transformer/diffusion_pytorch_model.safetensors").symlink_to(weights)

        encoder = load_encoder(base / "text_encoder", local_files_only=True)
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            view,
            text_encoder=encoder,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
    if device is None:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as original:
        source = original.convert("RGB").resize((512, 512))
    generator = torch.Generator(device="cpu").manual_seed(request["seed"])
    image = pipe(
        image=source, prompt=request["prompt"], generator=generator, **sampling
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
