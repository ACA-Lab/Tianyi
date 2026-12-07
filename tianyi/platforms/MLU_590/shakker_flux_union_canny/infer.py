"""Generate images from Canny edges with FLUX.1-dev Union Pro on MLU590."""

from tianyi.platforms.MLU_590.controlnet import configure

if __name__ == "__main__":
    configure()
    from tianyi.models.shakker_flux_union_canny.infer import main

    main(offload_device="mlu:0")
