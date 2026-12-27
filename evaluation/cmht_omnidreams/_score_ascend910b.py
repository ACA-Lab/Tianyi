"""Run the two CMHT judges with the Ascend VBench dependencies."""

from functools import partial

from evaluation.vbench_i2v._score_ascend910b import score
from evaluation.vbench_t2v._score_ascend910b import run


def evaluate():
    from evaluation.cmht_omnidreams._score import main

    score(partial(main, device="cpu", threads=4))


if __name__ == "__main__":
    run(evaluate, threads=4)
