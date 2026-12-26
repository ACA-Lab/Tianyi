"""Generate images with OpenFLUX.1 FP8 on MetaX C500."""

from tianyi.models.openflux_1_fp8.infer import main

if __name__ == "__main__":
    main(server_args=["--disable-all-custom-nodes"])
