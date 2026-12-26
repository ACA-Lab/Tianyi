"""Run the scalar logit on CPU and match the Euler ancestral noise sequence."""

from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

install_er_sde_cpu_schedule()
install_sampler()

NODE_CLASS_MAPPINGS = {}
