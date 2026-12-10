"""Generate images with the AsymFLUX.2 Klein 9B pixel pipeline on MLU590."""

import sys
import warnings
from pathlib import Path


def install_cpu_position_tables():
    import torch
    from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed
    from diffusers.schedulers import UniPCMultistepScheduler

    rotary = Flux2PosEmbed.forward
    timesteps = UniPCMultistepScheduler.set_timesteps

    def rotary_forward(self, ids):
        if ids.device.type == "mlu":
            return tuple(value.to(ids.device) for value in rotary(self, ids.cpu()))
        return rotary(self, ids)

    def set_timesteps(
        self, num_inference_steps=None, device=None, sigmas=None, mu=None
    ):
        if device is not None and torch.device(device).type == "mlu":
            timesteps(self, num_inference_steps, "cpu", sigmas, mu)
            self.timesteps = self.timesteps.to(device)
        else:
            timesteps(self, num_inference_steps, device, sigmas, mu)

    Flux2PosEmbed.forward = rotary_forward
    UniPCMultistepScheduler.set_timesteps = set_timesteps


def load_pipeline(config):
    import torch
    from huggingface_hub import snapshot_download
    from lakonlab.models.architectures import OklabColorEncoder
    from lakonlab.models.diffusions.schedulers import FlowAdapterScheduler
    from lakonlab.pipelines.pipeline_pixelflux2_klein import PixelFlux2KleinPipeline

    from tianyi.models.modelscope_files import download_files
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.set_num_threads(4)
    install_cpu_position_tables()
    base = download_files(**config["base"])
    adapter = snapshot_download(**config["adapter"])
    pipe = PixelFlux2KleinPipeline.from_pretrained(
        str(base),
        vae=OklabColorEncoder(use_affine_norm=True, mean=(0.56, 0.0, 0.01), std=0.16),
        scheduler=FlowAdapterScheduler(**config["scheduler"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.load_lakonlab_adapter(
        adapter, target_module_name="transformer", local_files_only=True
    )
    return pipe.to("mlu:0")


def main():
    for optional in ("transformer_engine", "xformers"):
        sys.modules[optional] = None
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")

    from tianyi.models.text_to_image import run_cli

    config = (
        Path(__file__).resolve().parents[3] / "models/asymflux2_klein_9b/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        __doc__,
        sampling_overrides={"orthogonal_guidance": 1.0, "clamp_denoised": True},
    )


if __name__ == "__main__":
    main()
