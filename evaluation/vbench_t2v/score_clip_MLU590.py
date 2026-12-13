"""Run the shared single-clip judges with MLU590 precision settings."""

from evaluation.vbench_t2v.score_clip import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main()
