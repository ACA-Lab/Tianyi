from evaluation.vbench_t2v._score_ascend910b import run
from evaluation.vbench_t2v.score_clip import main

if __name__ == "__main__":
    run(main, threads=4)
