import torch

from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("vishu_the_cat", native_cpu=True)
