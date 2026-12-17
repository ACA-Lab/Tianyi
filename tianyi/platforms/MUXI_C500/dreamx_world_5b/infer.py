"""Generate camera-controlled DreamX videos on MetaX C500."""

import struct

import diffusers
import torch
import transformers
from torch.overrides import TorchFunctionMode

from tianyi.models.dreamx_world_5b import infer
from tianyi.models.video_diffusion import write_truncated_video
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


class DreamXNoise(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in (torch.randn, torch.randn_like):
            return func(*args, **kwargs)

        # Keep the device stream advancing across the latent and nine scheduler draws.
        state = torch.cuda.get_rng_state()
        sample = func(*args, **kwargs)
        if sample.shape not in ((1, 9, 48, 44, 80), (3, 48, 44, 80)):
            return sample
        seed, offset = struct.unpack("<QQ", state.numpy())
        values = normal(seed, sample.numel(), start_offset=offset)
        return torch.from_numpy(values).reshape_as(sample).to(sample)


if __name__ == "__main__":
    # Keep MACA FlashAttention in DreamX and skip the loaders' Triton kernels.
    diffusers.utils.import_utils._flash_attn_available = False
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False
    # The VBench clips were encoded by truncating the corrected RGB values.
    infer.write_rounded_video = write_truncated_video
    with DreamXNoise():
        infer.main()
