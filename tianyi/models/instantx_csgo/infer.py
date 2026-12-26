"""Generate styled images with the InstantX CSGO 4/32 adapter."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    StableDiffusionXLControlNetPipeline,
)
from huggingface_hub import hf_hub_download, snapshot_download
from ip_adapter import CSGO
from ip_adapter.utils import BLOCKS, controlnet_BLOCKS
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


class CSGOFullControlNet(CSGO):
    def load_ip_adapter(self):
        state = torch.load(
            self.ip_ckpt, map_location="cpu", mmap=True, weights_only=True
        )
        self.content_image_proj_model.load_state_dict(state["content_image_proj"])
        self.style_image_proj_model.load_state_dict(state["style_image_proj"])
        torch.nn.ModuleList(self.pipe.unet.attn_processors.values()).load_state_dict(
            state["ip_adapter"]
        )
        controlnet = self.pipe.controlnet
        controlnet.load_state_dict(state["controlnet"])
        torch.nn.ModuleList(controlnet.attn_processors.values()).load_state_dict(
            state["controlnet_adapter_modules"]
        )


def load_pipeline(config, *, device="cuda", threads=8):
    torch.set_num_threads(threads)
    base = download_files(**config["base"])
    vae = AutoencoderKL.from_pretrained(
        snapshot_download(**config["vae"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    tile = config["tile"]
    with TemporaryDirectory(prefix="csgo-controlnet-") as directory:
        root = Path(directory)
        (root / "config.json").symlink_to(hf_hub_download(**tile["config"]))
        (root / "diffusion_pytorch_model.safetensors").symlink_to(
            hf_hub_download(**tile["weights"])
        )
        controlnet = ControlNetModel.from_pretrained(
            root, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
        )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        base,
        vae=vae,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        add_watermarker=False,
    )
    encoder = Path(snapshot_download(**config["encoder"])) / "sdxl_models/image_encoder"
    model = CSGOFullControlNet(
        pipe,
        str(encoder),
        hf_hub_download(**config["adapter"]),
        torch.device("cpu"),
        num_content_tokens=4,
        num_style_tokens=32,
        target_content_blocks=BLOCKS["content"],
        target_style_blocks=BLOCKS["style"],
        controlnet_adapter=True,
        controlnet_target_content_blocks=controlnet_BLOCKS["content"],
        controlnet_target_style_blocks=controlnet_BLOCKS["style"],
        content_model_resampler=True,
        style_model_resampler=True,
    )
    model.device = torch.device(device)
    pipe.to(model.device)
    for module in (
        model.content_image_encoder,
        model.image_encoder,
        model.content_image_proj_model,
        model.style_image_proj_model,
    ):
        module.to(model.device)
    pipe.enable_vae_tiling()
    with urlopen(config["style_reference"], timeout=30) as response:
        with Image.open(BytesIO(response.read())) as source:
            reference = source.convert("RGB")
    return model, reference


@torch.inference_mode()
def generate(pipeline, request, sampling):
    model, reference = pipeline
    if request.get("image"):
        with Image.open(request["image"]) as source:
            reference = source.convert("RGB")
    content = Image.new("RGB", (sampling["width"], sampling["height"]))
    image = model.generate(
        pil_content_image=content,
        pil_style_image=reference,
        image=content,
        prompt=request["prompt"],
        seed=request["seed"],
        **sampling,
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
