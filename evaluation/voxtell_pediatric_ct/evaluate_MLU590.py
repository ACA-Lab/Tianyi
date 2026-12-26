"""Evaluate VoxTell on one Pediatric-CT-SEG case with MLU590."""

from evaluate import ROOT, main

if __name__ == "__main__":
    main(
        container=[ROOT / "scripts/run_mlu590.sh", "--voxtell-cpu", "-m"],
        models=ROOT / "tianyi/platforms/MLU_590",
        suffix="-mlu590",
    )
