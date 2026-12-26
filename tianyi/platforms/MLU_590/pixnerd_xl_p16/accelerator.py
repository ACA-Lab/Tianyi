"""Register the MLU accelerator for PixNerd's Lightning predictor."""

import torch
import torch_mlu  # noqa: F401
from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry


class MLUAccelerator(Accelerator):
    @staticmethod
    def is_available():
        return torch.mlu.is_available()

    @staticmethod
    def auto_device_count():
        return torch.mlu.device_count()

    @staticmethod
    def parse_devices(devices):
        if devices in ("auto", "-1", -1):
            return list(range(torch.mlu.device_count()))
        if isinstance(devices, int):
            return list(range(devices))
        if isinstance(devices, str):
            return [int(index) for index in devices.split(",")]
        return devices

    @staticmethod
    def get_parallel_devices(devices):
        return [torch.device("mlu", index) for index in devices]

    def setup_device(self, device):
        torch.mlu.set_device(device)

    def teardown(self):
        torch.mlu.synchronize()
        torch.mlu.empty_cache()

    def get_device_stats(self, device):
        return {
            "allocated_bytes": torch.mlu.memory_allocated(device),
            "reserved_bytes": torch.mlu.memory_reserved(device),
        }


AcceleratorRegistry.register("mlu", MLUAccelerator)
