"""Run the 50-pair PST50 editing benchmark."""

from evaluation.imgedit.evaluate import main
from evaluation.imgedit.evaluate_ascend910b import JUDGE_451

if __name__ == "__main__":
    main(ascend=True, judge_451=JUDGE_451, benchmark="pst50", settings="pst50.json")
