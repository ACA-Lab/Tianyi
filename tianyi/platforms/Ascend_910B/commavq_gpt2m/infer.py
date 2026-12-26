import cv2
import torch

from tianyi.models.commavq_gpt2m.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def configure():
    use_fp32()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)


if __name__ == "__main__":
    configure()
    main(device="npu:0")
