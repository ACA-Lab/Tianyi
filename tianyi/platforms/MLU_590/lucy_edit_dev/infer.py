"""Edit a video with Lucy-Edit-Dev on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.lucy_edit_dev.infer import main

    main(device="mlu:0")
