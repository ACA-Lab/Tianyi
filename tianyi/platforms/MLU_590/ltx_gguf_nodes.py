"""Use the LTX GGUF sampler and VAE padding on MLU590."""

from tianyi.platforms.MLU_590.ltx_ancestral import install_gguf_sampler

install_gguf_sampler()

NODE_CLASS_MAPPINGS = {}
