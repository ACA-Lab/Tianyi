"""Sample Fashion-MNIST images with the FP16 U-Net on MLU590."""

from tianyi.models.fashion_mnist_ddpm_5000.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
