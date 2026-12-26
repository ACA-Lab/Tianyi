"""Match the reference JPEG decoder and the Wan VAE's first causal convolution."""

import ctypes

import comfy.model_management as memory
import folder_paths
import numpy as np
import torch
from comfy.ops import disable_weight_init
from nodes import LoadImage
from PIL import Image, ImageOps


class PhantomReference(LoadImage):
    def load_image(self, image):
        path = folder_paths.get_annotated_filepath(image)
        if not path.lower().endswith((".jpg", ".jpeg")):
            return super().load_image(image)

        with Image.open(path) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            pixels = np.asarray(rgb, dtype=np.float32) / 255.0
        device = memory.intermediate_device()
        dtype = memory.intermediate_dtype()
        image = torch.from_numpy(pixels).unsqueeze(0).to(device=device, dtype=dtype)
        return image, torch.zeros((1, 64, 64), dtype=dtype, device=device)


encode_rgb = ctypes.CDLL("/opt/tianyi/phantom-wan.so").encode_rgb
encode_rgb.argtypes = [ctypes.c_void_p] * 3
encode_rgb.restype = None
conv3d = disable_weight_init.Conv3d._conv_forward


def causal_conv(self, input, weight, bias, autopad=None, *args, **kwargs):
    if (
        autopad == "causal_zero"
        and input.shape == (1, 3, 1, 480, 832)
        and weight.shape == (96, 3, 3, 3, 3)
        and bias is not None
        and input.dtype == weight.dtype == bias.dtype == torch.bfloat16
        and self.padding == (0, 1, 1)
        and self.stride == self.dilation == (1, 1, 1)
        and self.groups == 1
    ):
        frame = input[:, :, 0].cpu().float().contiguous()
        padded = torch.nn.functional.pad(frame, (1, 1, 1, 1))
        kernel = weight[:, :, -1].cpu().float().contiguous()
        output = torch.empty((1, 96, 480, 832), device="cpu", dtype=torch.float32)
        encode_rgb(padded.data_ptr(), kernel.data_ptr(), output.data_ptr())
        # The convolution rounds to BF16 before the bias addition.
        output = output.bfloat16() + bias.cpu().view(1, -1, 1, 1)
        return output.unsqueeze(2).to(input.device)
    return conv3d(self, input, weight, bias, autopad, *args, **kwargs)


disable_weight_init.Conv3d._conv_forward = causal_conv
NODE_CLASS_MAPPINGS = {"PhantomReference": PhantomReference}
