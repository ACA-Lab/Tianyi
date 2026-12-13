"""Compare each generated view with the composited ImageDream input on MLU590."""

from evaluation.imagedream_sdxl.score import ROOT, score
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    score(ROOT, composited=True, device="mlu")
