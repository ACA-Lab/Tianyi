import torch

from evaluation.movebench_psnr.evaluate import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode():
        main()
