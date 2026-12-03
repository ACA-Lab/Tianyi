"""Evaluate DocuGAN against all 57 RVL-CDIP-N test invoices on one A100."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("rvlcdn_invoice", __doc__, profile="a100-cu124-parquet19")
