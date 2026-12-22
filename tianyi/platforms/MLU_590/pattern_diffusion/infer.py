"""Run Pattern Diffusion on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()

    from tianyi.models.pattern_diffusion.infer import main

    main(device="mlu:0")
