import torch
from lightx2v.common.ops import utils as storage
from lightx2v.models.schedulers.wan import scheduler

from tianyi.models.wan21_lightx2v_i2v_14b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def offload(tensor, transpose=False, dtype=None):
    # Use pageable memory for block offload on 910B.
    cpu = torch.empty(tensor.shape, dtype=dtype or tensor.dtype, device="cpu")
    cpu.copy_(tensor)
    return cpu.t() if transpose else cpu


def latent_noise(shape, *, generator, device, dtype):
    noise = sfu_noise(shape, generator=generator, device="cpu", dtype=dtype)
    return noise.add_(0.0).to(device)


if __name__ == "__main__":
    use_fp32()
    storage.create_pin_tensor = offload
    scheduler.draw_noise = latent_noise
    main(sampling_overrides={"rope_type": "torch_real_rope", "modulate_type": "torch"})
