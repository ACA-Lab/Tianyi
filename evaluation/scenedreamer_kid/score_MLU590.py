"""Score SceneDreamer landscapes on MLU590."""

from pathlib import Path

from evaluation.scenedreamer_kid.score import score
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    score(Path("/outputs"), device="mlu:0")
