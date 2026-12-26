"""Generate four-frame Text2Video-Zero Arcane clips on MLU590."""

from tianyi.platforms.MLU_590.text2video_zero import generate

if __name__ == "__main__":
    generate("text2video_zero_arcane", __doc__)
