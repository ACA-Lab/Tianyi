"""Generate premultiplied RGB and alpha videos with TransPixar on C500."""

import rgba_utils
import torch
from diffusers import CogVideoXDPMScheduler
from huggingface_hub import hf_hub_download, snapshot_download
from pipeline_rgba import CogVideoXPipeline

from tianyi.models.transpixar import infer
from tianyi.models.transpixar.infer import generate as generate_video

from . import text_encoder
from .attention import RGBAAttention


def load_pipeline(config):
    base = snapshot_download(**config["checkpoint"])
    lora = hf_hub_download(**config["lora"])
    pipe = CogVideoXPipeline.from_pretrained(base, torch_dtype=torch.bfloat16)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    pipe.to("cuda")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    rgba_utils.prepare_for_rgba_inference(
        pipe.transformer, rgba_weights_path=lora, device="cuda", dtype=torch.bfloat16
    )
    text_encoder.install(pipe.text_encoder)
    return pipe


def generate(pipe, prompt, generator, sampling):
    # Restart the first two attention blocks for each clip in a request file.
    rgba_utils.F = RGBAAttention()
    return generate_video(pipe, prompt, generator, sampling)


if __name__ == "__main__":
    infer.load_pipeline = load_pipeline
    infer.generate = generate
    infer.main()
