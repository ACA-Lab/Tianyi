"""Evaluate next-token perplexity on the 100-row WikiText-2 raw probe."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("wikitext2_perplexity", __doc__)
