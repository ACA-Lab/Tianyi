"""Install Claymation's ComfyUI nodes in the inference process."""

from tianyi.platforms.MLU_590.ltx23_claymation.lora import install_lora

from .style import NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS
from .style import install_bf16_rms_norm, install_sampler, install_weight_budget

install_weight_budget(reserve=2 * 1024**2)
install_sampler()
install_bf16_rms_norm()
install_lora()
