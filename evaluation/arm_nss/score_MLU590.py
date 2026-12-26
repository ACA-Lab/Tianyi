"""Score the full NSS test sequence with the Arm Model Gym evaluator."""

from pathlib import Path

from ng_model_gym.api import do_evaluate
from ng_model_gym.core.utils.enum_definitions import TrainEvalMode

from evaluation.arm_nss.score import download_test_set
from tianyi.models.arm_nss.infer import CONFIG, download_checkpoint, load_config
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    set_precision()
    params = load_config(CONFIG, download_test_set())
    params.output.dir = Path("/outputs")
    do_evaluate(params, download_checkpoint(), TrainEvalMode.FP32)


if __name__ == "__main__":
    main()
