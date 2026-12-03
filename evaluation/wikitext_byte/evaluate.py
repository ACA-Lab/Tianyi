"""Evaluate 20-byte span reconstruction on 100 WikiText-103 test examples."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("wikitext_byte", __doc__)
