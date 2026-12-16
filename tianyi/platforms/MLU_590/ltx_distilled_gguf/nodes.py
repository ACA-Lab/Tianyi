"""Keep the scalar logit on CPU and match the seven ancestral noise draws."""

from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

install_er_sde_cpu_schedule()
install_sampler()

NODE_CLASS_MAPPINGS = {}
