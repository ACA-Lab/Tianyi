"""Run the Yume-5B image sampler on one Ascend 910B."""

from types import MethodType

import torch
from torch.nn import functional as F

from tianyi.platforms.Ascend_910B.device import use_fp32


def project_fp32(layer, x):
    """Keep the stored weights in BF16 outside Yume's FP32 projections."""
    return F.linear(x, layer.weight.float(), layer.bias.float())


def cast_inputs(value):
    """Match the BF16 input cast at the root of the single-rank FSDP model."""
    if isinstance(value, list):
        return [cast_inputs(item) for item in value]
    if isinstance(value, dict):
        return {name: cast_inputs(item) for name, item in value.items()}
    if torch.is_tensor(value) and value.is_floating_point():
        return value.bfloat16()
    return value


@torch.no_grad()
def generate(args, create_scaled_videos, sample_one):
    from wan23 import Yume
    from wan23.configs import WAN_CONFIGS

    use_fp32()
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(8)
    device = torch.device("npu:0")
    pipe = Yume(
        config=WAN_CONFIGS["ti2v-5B"],
        checkpoint_dir=args.checkpoint_dir,
        device_id=0,
        t5_cpu=args.t5_cpu,
    )
    model = pipe.model.eval().requires_grad_(False).to(device, torch.bfloat16)
    for name in (
        "time_embedding.0",
        "time_embedding.2",
        "time_projection.1",
        "head.head",
    ):
        layer = model.get_submodule(name)
        layer.forward = MethodType(project_fp32, layer)

    def transformer(x, **kwargs):
        return model(cast_inputs(x), **cast_inputs(kwargs))

    data, count = create_scaled_videos(args.jpg_dir, total_frames=17, H1=480, W1=832)
    for step in range(1, count + 1):
        sample_one(
            transformer=transformer,
            not_apply_cfg_solver=args.not_apply_cfg_solver,
            device=device,
            dataset_ddp=data,
            video_output_dir=args.video_output_dir,
            rand_num_img=args.rand_num_img,
            num_euler_timesteps=args.num_euler_timesteps,
            vae=pipe.vae,
            step=step,
            wan_i2v=pipe,
            rank=0,
            world_size=1,
            image_sample=True,
            caption_path=args.caption_path,
            seed=args.seed,
        )
