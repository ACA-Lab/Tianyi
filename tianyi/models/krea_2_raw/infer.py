"""Generate with Krea 2 Raw on two A100 GPUs."""

from pathlib import Path

from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import Krea2Pipeline

from tianyi.models.krea2_native import load_base
from tianyi.models.text_to_image import run_cli


class TwoGPUKreaPipeline(Krea2Pipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config):
    pipe = load_base(config, pipeline_class=TwoGPUKreaPipeline)
    pipe.transformer.to("cuda:0")
    pipe.vae.float().to("cuda:0")
    pipe.text_encoder.to("cuda:1")
    add_hook_to_module(
        pipe.text_encoder,
        AlignDevicesHook(execution_device="cuda:1", io_same_device=True),
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
