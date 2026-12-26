"""Generate an image with NitroSD-Realism and its shifted LCM timesteps."""

from pathlib import Path

import torch
from diffusers import LCMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


class ShiftedLCMScheduler(LCMScheduler):
    def set_timesteps(self, *args, **kwargs):
        super().set_timesteps(*args, **kwargs)
        self.solver_timesteps = self.timesteps
        self.timesteps = torch.div(
            self.timesteps * self.config.shifted_timestep,
            self.config.num_train_timesteps,
            rounding_mode="floor",
        )

    def step(self, model_output, timestep, sample, generator=None, return_dict=True):
        if self.step_index is None:
            self._init_step_index(timestep)
        model_timesteps = self.timesteps
        self.timesteps = self.solver_timesteps
        try:
            return super().step(model_output, timestep, sample, generator, return_dict)
        finally:
            self.timesteps = model_timesteps


def load_pipeline(config, device="cuda:0", *, checkpoint_device=None):
    base = Path(snapshot_download(**config["base"]))
    checkpoint = hf_hub_download(**config["unet"])
    unet = UNet2DConditionModel.from_config(
        UNet2DConditionModel.load_config(base / "unet")
    ).to(device, torch.float16)
    unet.load_state_dict(load_file(checkpoint, device=checkpoint_device or device))
    scheduler = ShiftedLCMScheduler.from_pretrained(
        base,
        subfolder="scheduler",
        original_inference_steps=config["original_inference_steps"],
    )
    scheduler.register_to_config(shifted_timestep=config["shifted_timestep"])
    return StableDiffusionXLPipeline.from_pretrained(
        base,
        unet=unet,
        scheduler=scheduler,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
