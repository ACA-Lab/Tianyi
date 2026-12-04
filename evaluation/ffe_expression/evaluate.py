"""Evaluate 50 FFE-Bench human expression edits with the ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="ffe_expression", dataset_profile="a100-cu124-parquet19-cpu")
