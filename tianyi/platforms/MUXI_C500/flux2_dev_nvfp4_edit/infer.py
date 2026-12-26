"""Run the FLUX.2-dev-NVFP4 editing workflow on MetaX C500."""

from tianyi.models.flux2_dev_nvfp4_edit.infer import main

if __name__ == "__main__":
    main(server_args=("--disable-dynamic-vram", "--disable-all-custom-nodes"))
