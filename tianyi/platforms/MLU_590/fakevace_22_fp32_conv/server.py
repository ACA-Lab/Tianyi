"""Use fused self-attention and text cross-attention for FakeVace2.2."""

from tianyi.platforms.MLU_590.comfy_wan_attention import enable_contiguous_attention
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad


def prepare():
    # Each 2 × 2 patch covers four latent pixels in one of 21 latent frames.
    tokens = 21 * (480 // 16) * (832 // 16)
    enable_contiguous_attention((40, tokens, 128), context_length=512)
    enable_reflection_pad()


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
