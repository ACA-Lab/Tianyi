"""Evaluate 50 reconstructed VDEBench word-fill tasks with the ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="vde_wordfill")
