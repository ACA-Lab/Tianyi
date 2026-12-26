"""Apply the fixed Hosoda CartoonGAN style on MLU590."""

from tianyi.platforms.MLU_590.cartoongan import run

if __name__ == "__main__":
    run("anime_background_gan_hosoda", __doc__)
