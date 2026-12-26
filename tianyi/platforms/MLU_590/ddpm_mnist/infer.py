"""Generate handwritten digits with DDPM MNIST on MLU590."""

from tianyi.models.ddpm_mnist.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
