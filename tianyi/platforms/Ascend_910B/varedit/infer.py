import torch

from tianyi.models.varedit.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.backends.mha.set_fastpath_enabled(False)
    main()
