"""Evaluate T5 teacher-forced span denoising on WikiText-103 raw."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("wikitext_span_nll", __doc__, profile="a100-cu124-parquet19-tr457")
