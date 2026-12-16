"""Place the LTX denoiser and both decoders on MLU590."""

from .style import NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS
from .style import install_av_offload, install_sampler

install_av_offload()
install_sampler()
