"""Run PixArt-XL/2 1024 MS on MLU590."""

from diffusers import PixArtAlphaPipeline

from tianyi.platforms.MLU_590.pixart import run

if __name__ == "__main__":
    run("pixart_xl_2_1024_ms", __doc__, pipeline_class=PixArtAlphaPipeline)
