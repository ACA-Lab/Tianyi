"""Install the low-VRAM LTX-2.3 style nodes."""

from .style import NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS
from .style import install_sampler, install_weight_budget

install_weight_budget()
install_sampler()
