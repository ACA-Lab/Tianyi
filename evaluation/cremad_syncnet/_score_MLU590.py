"""Run the official LatentSync SyncNet evaluator on MLU590."""

from pathlib import Path

from evaluation.cremad_syncnet.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(Path("/outputs"), device="mlu:0")
