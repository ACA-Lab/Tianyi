"""Apply the fixed Miyazaki CartoonGAN style on MLU590."""

from tianyi.platforms.MLU_590.cartoongan import run

if __name__ == "__main__":
    run("anime_background_gan_miyazaki", __doc__)
