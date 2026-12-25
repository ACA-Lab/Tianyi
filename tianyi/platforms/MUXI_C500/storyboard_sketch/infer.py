"""Generate Storyboard Sketch images with SDXL on MetaX C500."""

from pathlib import Path
from types import MethodType

from diffusers.models.attention_processor import AttnProcessor
from peft.tuners.lora import model as lora
from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_storyboard(config):
    pipe = load_pipeline(config)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
    )
    # The adapter weights already include the configured scale.
    pipe.fuse_lora(
        components=["unet", "text_encoder", "text_encoder_2"], lora_scale=1.0
    )
    pipe.unload_lora_weights()

    pipe.unet.set_attn_processor(AttnProcessor())
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        for layer in encoder.text_model.encoder.layers:
            attention = layer.self_attn
            attention.forward = MethodType(CLIPAttention.forward, attention)
    return pipe


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(load_storyboard, Path(__file__).with_name("config.json"), __doc__)
