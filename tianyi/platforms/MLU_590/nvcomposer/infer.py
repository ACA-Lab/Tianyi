"""Generate a spherical camera trajectory from two unposed views."""

import argparse
import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def load_model(config):
    from main.evaluation.funcs import load_model_checkpoint
    from omegaconf import OmegaConf
    from utils.utils import instantiate_from_config

    torch.set_float32_matmul_precision("medium")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    checkpoint = hf_hub_download(**config["checkpoint"])
    model_config = OmegaConf.load(
        "/opt/tianyi/nvcomposer/configs/dual_stream/nvcomposer.yaml"
    ).model
    model_config.params.train_with_multi_view_feature_alignment = False
    model = instantiate_from_config(model_config).to("mlu").half()
    return load_model_checkpoint(model, checkpoint).eval()


@torch.no_grad()
def generate(model, images, *, height, width, seed, steps, angle_x, angle_y, radius):
    from core.models.samplers.ddim import DDIMSampler
    from main.evaluation.utils_eval import process_inference_batch
    from nvcomposer_views import compose_data_item

    num_views = model.temporal_length
    target_views = num_views - len(images)
    torch.manual_seed(seed)
    with torch.autocast("mlu", dtype=torch.float16):
        data = compose_data_item(
            num_views=num_views,
            cond_pil_image_list=images,
            camera_mode=0,
            image_size=[height, width],
            spherical_angle_x=angle_x,
            spherical_angle_y=angle_y,
            spherical_radius=radius,
        )
        cond, uc, uc_extra, reconstruction = process_inference_batch(
            1.0, data, model, with_uncondition_extra=True
        )
        # Preserve the generator position for the eight DDIM steps.
        shape = (num_views, model.channels, height // 8, width // 8)
        native = torch.randn(
            (reconstruction.shape[0], *shape), device=model.device, dtype=model.dtype
        )
        noise = (
            torch.from_numpy(normal_noise(seed, 0, native.numel()))
            .view(native.shape)
            .to(native)
        )
        samples, _ = DDIMSampler(model).sample(
            steps,
            batch_size=reconstruction.shape[0],
            shape=shape,
            conditioning=cond,
            verbose=True,
            unconditional_conditioning=uc,
            unconditional_guidance_scale=1.0,
            unconditional_conditioning_extra=uc_extra,
            unconditional_guidance_scale_extra=1.0,
            x_T=noise,
            expand_mode=False,
            num_target_views=target_views,
            num_condition_views=len(images),
            dense_expansion_ratio=None,
            pred_x0_post_process_function=None,
            pred_x0_post_process_function_kwargs=None,
        )
        if samples.size(2) > 4:
            samples = samples[:, :target_views, :4]
        frames = model.decode_first_stage(samples)[:, :target_views]
    return ((frames + 1) / 2).clamp(0, 1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--angle-x", type=float, default=0)
    parser.add_argument("--angle-y", type=float, default=5)
    parser.add_argument("--radius", type=float, default=1)
    args = parser.parse_args()
    from nvcomposer_views import tensor_to_mp4

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    frames = generate(
        load_model(config),
        images,
        height=config["height"],
        width=config["width"],
        seed=args.seed,
        steps=args.steps,
        angle_x=args.angle_x,
        angle_y=args.angle_y,
        radius=args.radius,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_mp4(frames, str(args.output), fps=6)


if __name__ == "__main__":
    main()
