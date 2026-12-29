"""Run the four-step Seko V1 Wan2.2 I2V adapters on Ascend 910B."""

import re
from pathlib import Path

import torch
from lightx2v.common.ops.tensor import DefaultTensor
from lightx2v.utils.registry_factory import TENSOR_REGISTER

from tianyi.models.wan22_i2v_seko_v1 import infer
from tianyi.models.wan_distilled_lightx2v import generate
from tianyi.platforms.Ascend_910B.device import use_fp32


class PageableTensor(DefaultTensor):
    """Stage the two experts in pageable RAM to stay within the host pinning limit."""

    def _create_cpu_pin_tensor(self, tensor):
        return torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu").copy_(tensor)

    def _can_copy_async(self):
        return not hasattr(self, "pin_tensor") or self.pin_tensor.is_pinned()

    def to_cpu(self, non_blocking=False):
        return super().to_cpu(non_blocking=non_blocking and self._can_copy_async())

    def to_cuda(self, non_blocking=False):
        return super().to_cuda(non_blocking=non_blocking and self._can_copy_async())

    def load_state_dict(self, destination, block_index, adapter_block_index=None):
        index = adapter_block_index if self.is_post_adapter else block_index
        if index is None:
            raise ValueError("Missing adapter block index")
        name = re.sub(r"\.\d+", f".{index}", self.tensor_name, count=1)
        if name not in destination:
            self.tensor = None
            return
        source = destination[name]
        self.tensor = self.tensor_cuda_buffer.copy_(
            source, non_blocking=source.device.type != "cpu" or source.is_pinned()
        )


if __name__ == "__main__":
    use_fp32()
    TENSOR_REGISTER["Default"] = PageableTensor
    with torch.inference_mode():
        generate(
            Path(infer.__file__).with_name("config.json"),
            sampling_overrides={
                "rope_type": "torch_real_rope",
                "modulate_type": "torch",
            },
        )
