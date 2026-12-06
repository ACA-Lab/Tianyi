"""Evaluate AnyLight on 50 HY3D-Bench relighting pairs with ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="anylight", dataset_profile="a100-cu124-anylight-prep")
