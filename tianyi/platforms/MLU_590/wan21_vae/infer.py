"""Reconstruct nine RGB frames with the Wan 2.1 video VAE on MLU590."""

from comfy import model_management

from tianyi.models.video_vae import main
from tianyi.models.wan21_vae import infer
from tianyi.models.wan21_vae.infer import SIZE, reconstruct
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["load_model", "reconstruct", "SIZE"]


def load_model():
    set_precision()
    model_management.xformers_enabled_vae = lambda: False
    model_management.pytorch_attention_enabled_vae = lambda: True
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    main(load_model, reconstruct, SIZE, device="mlu")
