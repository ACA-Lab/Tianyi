"""Keep the storyboard reference encoder's 3D convolutions in FP32."""

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .iclora import LTXAddVideoICLoRAGuide


class GuideConvolutions(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.conv3d or args[1].shape[-3:] != (3, 3, 3):
            return func(*args, **kwargs)

        x, weight, *rest = args
        bias = rest.pop(0) if rest else kwargs.pop("bias", None)
        with torch.autocast("mlu", enabled=False):
            output = F.conv3d(
                x.float(),
                weight.float(),
                None if bias is None else bias.float(),
                *rest,
                **kwargs,
            )
        return output.to(x.dtype)


class StoryboardGuide(LTXAddVideoICLoRAGuide):
    @classmethod
    def encode(cls, *args, **kwargs):
        with GuideConvolutions():
            return super().encode(*args, **kwargs)


NODE_CLASS_MAPPINGS = {"LTXAddVideoICLoRAGuide": StoryboardGuide}
