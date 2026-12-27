import torch

from tianyi.models.vggsfm.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def configure():
    use_fp32()
    # The fused MHA path mixes FP16 tracks with FP32 projection biases.
    torch.backends.mha.set_fastpath_enabled(False)


if __name__ == "__main__":
    configure()
    main()
