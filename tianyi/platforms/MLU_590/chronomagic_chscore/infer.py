"""Compute ChronoMagic CHScore with CoTracker 2 on MLU590."""

from tianyi.models.chronomagic_chscore.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

from .tracker import adapt_tracker

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", setup=adapt_tracker)
