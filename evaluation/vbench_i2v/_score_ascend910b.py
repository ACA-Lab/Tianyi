"""Keep DreamSim's PEFT adapters on CPU during VBench I2V scoring."""

from unittest.mock import patch

from evaluation.vbench_t2v._score_ascend910b import run


def score(main=None):
    if main is None:
        from evaluation.vbench_i2v._score import main

    with (
        patch("peft.peft_model.infer_device", return_value="cpu"),
        patch("peft.utils.save_and_load.infer_device", return_value="cpu"),
    ):
        main()


if __name__ == "__main__":
    run(score)
