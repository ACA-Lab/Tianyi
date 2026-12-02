"""Generate images with the original AuraFlow model on two NVIDIA A100s."""

from pathlib import Path

from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import AuraFlowPipeline, FlowMatchEulerDiscreteScheduler

from tianyi.models.aura_flow_pipeline import load_components
from tianyi.models.text_to_image import run_cli


class TwoGPUAuraFlowPipeline(AuraFlowPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config):
    pipe = load_components(config, TwoGPUAuraFlowPipeline)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    pipe.transformer.to("cuda:0")
    pipe.vae.to("cuda:0")
    pipe.text_encoder.to("cuda:1")
    add_hook_to_module(
        pipe.text_encoder,
        AlignDevicesHook(execution_device="cuda:1", io_same_device=True),
    )
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
