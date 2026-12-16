"""Generate images with the Illustrious EyeSize slider on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.illustrious_eye_size import infer
from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.platforms.MUXI_C500.illustrious_eye_size.convolution import split_bias
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import clip_layer_norm
from tianyi.platforms.MUXI_C500.xinsir_scribble_sdxl.infer import group_norm


def load_pipeline(config):
    pipe = load_sdxl(
        dict(config, torch_dtype="float16", load_options={"add_watermarker": False}),
        device="cpu",
        upcast_vae=True,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="eye_size_slider"
    )
    pipe.set_adapters(["eye_size_slider"], adapter_weights=[config["adapter_scale"]])
    split_bias(pipe.unet)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
    for layer in pipe.text_encoder_2.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    return pipe.to("cuda:0")


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
