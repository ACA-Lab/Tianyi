"""Run the CompVis 256-pixel latent diffusion model on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()

    from tianyi.models.ldm_text2im_large_256.infer import main

    main(device="mlu:0")
