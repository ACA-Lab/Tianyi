"""Use the shared GoPro crops and PSNR on MLU590."""

from .score import main

if __name__ == "__main__":
    main(model_package="tianyi.platforms.MLU_590")
