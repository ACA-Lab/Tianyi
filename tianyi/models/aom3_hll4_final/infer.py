"""Generate with the AOM3 HLL4 Final SD1.x checkpoint."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, PNDMScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


class RetryNaNDecoder(AutoencoderKL):
    """Retry an all-NaN FP16 decode with the same latent in FP32."""

    def decode(self, z, *args, **kwargs):
        if not torch.isfinite(z).all():
            raise FloatingPointError("Non-finite denoised latent")
        output = super().decode(z.to(self.dtype), *args, **kwargs)
        sample = output[0]
        if self.dtype == torch.float16 and torch.isnan(sample).all():
            self.float()
            output = super().decode(z.float(), *args, **kwargs)
            sample = output[0]
        if not torch.isfinite(sample).all():
            raise FloatingPointError("Non-finite VAE output")
        return output


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    vae = RetryNaNDecoder.from_single_file(
        hf_hub_download(**config["checkpoint"]),
        original_config=hf_hub_download(**config["original_config"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return load_single_file(
        config, device=device, scheduler_class=PNDMScheduler, vae=vae
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
