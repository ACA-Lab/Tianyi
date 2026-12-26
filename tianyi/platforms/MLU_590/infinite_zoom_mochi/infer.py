"""Run Genmo's InfiniteZoom Mochi sampler on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.infinite_zoom_mochi.infer import main

    main()
