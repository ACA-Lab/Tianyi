"""Run SD PixelArt SpriteSheet Generator on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("pixelart_spritesheet_generator", __doc__)
