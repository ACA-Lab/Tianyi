"""Generate images with AnyLoRA and its FP32 VAE on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("lykon_anylora", __doc__, upcast_vae=True)
