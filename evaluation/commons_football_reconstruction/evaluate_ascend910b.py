import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate("commons_football_reconstruction", ["flux2_small_decoder"], "football")
