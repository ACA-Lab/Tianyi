import torch

from tianyi.models.dreamx_world_5b_cam.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode():
        main(device="npu:0", offload=False)
