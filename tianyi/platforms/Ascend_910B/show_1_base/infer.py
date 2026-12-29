"""Run the five Show-1 stages with CPU offload on Ascend 910B."""

from unittest.mock import patch

import accelerate
import torch
from accelerate import cpu_offload_with_hook

from tianyi.models.show_1_sr1.infer import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def offload(model, execution_device, prev_module_hook=None):
    device = torch.device("npu", execution_device.index)
    return cpu_offload_with_hook(model, device, prev_module_hook=prev_module_hook)


if __name__ == "__main__":
    use_fp32()
    with cpu_generator(), patch.object(accelerate, "cpu_offload_with_hook", offload):
        main()
