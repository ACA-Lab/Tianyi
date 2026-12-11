"""Measure CHScore agreement with VBench preferences on MetaX C500."""

from evaluation.chronomagic_vbench.evaluate import ROOT, main

if __name__ == "__main__":
    main(ROOT / "tianyi/platforms/MUXI_C500/chronomagic_chscore/run.sh")
