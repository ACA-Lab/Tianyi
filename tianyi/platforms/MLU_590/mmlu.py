"""Run the EleutherAI likelihood backend on a single MLU590."""

import torch
import torch_mlu  # noqa: F401


def configure():
    if torch.mlu.device_count() != 1:
        raise RuntimeError("MMLU requires one visible MLU device")
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False


if __name__ == "__main__":
    configure()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()
