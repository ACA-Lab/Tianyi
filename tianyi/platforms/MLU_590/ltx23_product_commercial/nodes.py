"""Place the LTX denoiser and both decoders on MLU590."""

from .style import NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS
from .style import install_av_offload, install_bf16_rms_norm, install_sampler

# Clip 13 moves one extra layer before audio decoding, leaving less for video.
install_av_offload(audio_extra={12: 16781312})
install_bf16_rms_norm()
install_sampler()
