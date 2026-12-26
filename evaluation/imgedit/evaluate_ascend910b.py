"""Run ImgEdit generation and Judge scoring on one Ascend 910B."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(ascend=True)
