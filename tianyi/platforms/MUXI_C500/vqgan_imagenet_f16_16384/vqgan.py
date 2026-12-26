"""Keep the MetaX import path for the shared PyTorch VQGAN."""

from tianyi.models.vqgan_imagenet_f16_16384.torch_vqgan import VQModel, load_weights

__all__ = ["VQModel", "load_weights"]
