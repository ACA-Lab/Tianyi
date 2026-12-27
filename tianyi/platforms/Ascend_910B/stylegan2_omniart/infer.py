from torch_utils import persistence

from tianyi.models.stylegan2_omniart.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32


@persistence.import_hook
def enable_mixed_precision(meta):
    # The serialized synthesis blocks force FP32 on every non-CUDA device.
    meta.module_src = meta.module_src.replace(
        "if ws.device.type != 'cuda':", "if ws.device.type not in ('cuda', 'npu'):"
    )
    return meta


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
