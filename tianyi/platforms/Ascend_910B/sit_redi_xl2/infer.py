from functools import partial

import torch
import torch_npu  # noqa: F401

from tianyi.models.imagenet_sampling import main
from tianyi.models.sit_redi_xl2.infer import load_model
from tianyi.platforms.Ascend_910B.noise import normal_block


@torch.inference_mode()
def generate(net, vae, sample, *, label, seed):
    torch.manual_seed(seed)
    noise = torch.from_numpy(normal_block(seed, (1, 12, 32, 32), 0))
    labels = torch.tensor([label, 1000], device=vae.device)
    latents = sample(
        torch.cat([noise, noise]).to(vae.device),
        net.forward_with_cfg_vae,
        y=labels,
        cfg_scale=2.4,
    )[-1]
    return vae.decode(latents[:1, :4] / 0.18215).sample.cpu()


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = torch.npu.matmul.allow_hf32 = True
    main(partial(load_model, device="npu:0"), generate, __doc__)
