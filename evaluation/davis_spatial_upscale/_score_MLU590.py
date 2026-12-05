"""Run spatial upscaling and score the RGB frames in the MLU container."""

from tianyi.platforms.MLU_590.ltxv_spatial_upscaler.infer import configure_runtime

if __name__ == "__main__":
    configure_runtime()

    import cv2

    from evaluation.davis_spatial_upscale.score import main

    cv2.setNumThreads(4)
    main(device="mlu:0")
