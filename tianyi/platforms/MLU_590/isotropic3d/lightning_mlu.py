"""Single-device Lightning adapter using native MLU autocast and GradScaler."""

import torch
from pytorch_lightning.accelerators import Accelerator
from pytorch_lightning.plugins.precision import MixedPrecision
from pytorch_lightning.strategies import SingleDeviceStrategy


class MLUAccelerator(Accelerator):
    def setup_device(self, device):
        if device != torch.device("mlu:0"):
            raise ValueError(f"expected logical mlu:0, got {device}")
        torch.mlu.set_device(device)

    def teardown(self):
        torch.mlu.empty_cache()

    @staticmethod
    def parse_devices(devices):
        if devices != [0]:
            raise ValueError("this run requires [0] as logical MLU device list")
        return devices

    @staticmethod
    def get_parallel_devices(devices):
        return [torch.device("mlu", idx) for idx in devices]

    @staticmethod
    def auto_device_count():
        return torch.mlu.device_count()

    @staticmethod
    def is_available():
        return torch.mlu.device_count() == 1

    def get_device_stats(self, device):
        return torch.mlu.memory_stats(device)


class MixedMLU(MixedPrecision):
    def __init__(self):
        super().__init__("16-mixed", "mlu", scaler=torch.amp.GradScaler("mlu"))

    def autocast_context_manager(self):
        return torch.autocast("mlu", dtype=torch.float16)


def trainer_mlu_kwargs(config):
    config = dict(config)
    if config.pop("precision") != "16-mixed":
        raise ValueError("Isotropic3D requires 16-mixed precision")
    accelerator = MLUAccelerator()
    return {
        **config,
        "accelerator": accelerator,
        "devices": [0],
        # Lightning assigns this accelerator to the strategy after parsing the Trainer flags.
        "strategy": SingleDeviceStrategy(device="mlu:0"),
        "plugins": [MixedMLU()],
    }
