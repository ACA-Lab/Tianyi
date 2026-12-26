"""Generate images with MeinaMix v11 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("meina_mix_v11", __doc__)
