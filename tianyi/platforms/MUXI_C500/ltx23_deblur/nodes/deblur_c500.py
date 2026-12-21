"""Match the A100 video VAE rounding and LTXAV weight placement."""

from types import MethodType

import torch
from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE
from comfy.model_patcher import ModelPatcher

NODE_CLASS_MAPPINGS = {}
init_vae = VideoVAE.__init__
load = ModelPatcher.partially_load


def conv3d(self, inputs, weights, bias, autopad=None):
    # Accumulate BF16 products in FP32 and round before adding the BF16 bias.
    output = torch.nn.Conv3d._conv_forward(self, inputs.float(), weights.float(), None)
    output = output.to(inputs.dtype)
    if bias is not None:
        output.add_(bias.view(1, -1, 1, 1, 1))
    return output


def init_video_vae(self, *args, **kwargs):
    init_vae(self, *args, **kwargs)
    for layer in self.modules():
        if isinstance(layer, torch.nn.Conv3d):
            layer._conv_forward = MethodType(conv3d, layer)


def load_ltxav(self, device_to, extra_memory=0, force_patch_weights=False):
    # Match the A100 split between resident and offloaded LoRA layers.
    if type(self.model).__name__ == "LTXAV" and not self.loaded_size():
        extra_memory = min(extra_memory, int(26690.26 * 1024**2))
    return load(self, device_to, extra_memory, force_patch_weights)


VideoVAE.__init__ = init_video_vae
ModelPatcher.partially_load = load_ltxav
