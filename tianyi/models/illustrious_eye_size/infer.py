"""Generate images with the Illustrious EyeSize slider."""

from pathlib import Path

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion_xl import BASE_CONFIG
from tianyi.models.text_to_image import run_cli


class EyeSizePipeline(StableDiffusionXLPipeline):
    @property
    def _execution_device(self):
        return self.unet.device


def load_pipeline(config, *, device="cuda:0", encoder_devices=("cuda:1", "cuda:2")):
    checkpoint = hf_hub_download(**config["checkpoint"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    options = {
        "config": snapshot_download(**BASE_CONFIG),
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    vae = Float32Decoder.from_single_file(checkpoint, subfolder="vae", **options)
    pipe = EyeSizePipeline.from_single_file(
        checkpoint, vae=vae, add_watermarker=False, **options
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="eye_size_slider"
    )
    pipe.set_adapters(["eye_size_slider"], adapter_weights=[config["adapter_scale"]])
    pipe.unet.to(device)
    pipe.vae.to(device=device, dtype=torch.float32)
    pipe.vae.register_to_config(force_upcast=False)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    for encoder, encoder_device in (
        (pipe.text_encoder, encoder_devices[0]),
        (pipe.text_encoder_2, encoder_devices[1]),
    ):
        encoder.to(encoder_device)
        add_hook_to_module(
            encoder,
            AlignDevicesHook(execution_device=encoder_device, io_same_device=True),
        )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
