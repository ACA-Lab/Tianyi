"""Replay Euler ancestral noise for LTX video edits on MLU590."""

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

from .iclora import LTXAddVideoICLoRAGuide, LTXICLoRALoaderModelOnly
from .tiled_vae_decode import LTXVTiledVAEDecode


def draw_noise(seed, count, offset):
    # Each Philox counter supplies four values per thread on the A100.
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    counters = (count + 4 * threads - 1) // (4 * threads)
    return normal_noise(seed, offset // 4, count), offset + 4 * counters


install_sampler(draw_noise)

NODE_CLASS_MAPPINGS = {
    cls.__name__: cls
    for cls in (LTXAddVideoICLoRAGuide, LTXICLoRALoaderModelOnly, LTXVTiledVAEDecode)
}
