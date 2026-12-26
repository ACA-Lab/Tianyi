import av
import torch

from tianyi.models.zipmo_sparse.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def first_frame(path):
    with av.open(str(path)) as container:
        return torch.from_numpy(
            next(container.decode(video=0)).to_ndarray(format="rgb24")
        )


def initial_noise(samples, seed):
    values = normal_block(seed, (samples, 256, 16), 0)
    return torch.from_numpy(values).bfloat16().to("npu")


if __name__ == "__main__":
    use_fp32()
    main("npu", initial_noise, first_frame)
