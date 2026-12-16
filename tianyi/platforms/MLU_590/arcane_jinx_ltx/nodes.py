"""Place the LTX denoiser and both decoders on MLU590."""

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise

from .style import NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS
from .style import install_av_offload, install_bf16_rms_norm, install_sampler


def draw_noise(seed, count, offset):
    # Each 33-frame latent consumes one four-word Philox block per thread.
    return normal_noise(seed, offset // 4, count), offset + 4


install_av_offload()
install_bf16_rms_norm()
install_sampler(draw_noise)
