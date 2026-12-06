"""Generate CIFAR-10 images with R3GAN on MLU590."""

from tianyi.platforms.MLU_590.r3gan import run

if __name__ == "__main__":
    run("r3gan_cifar10")
