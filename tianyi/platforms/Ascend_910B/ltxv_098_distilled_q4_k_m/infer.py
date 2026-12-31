"""Run both stages of LTX-Video 0.9.8 Distilled Q4_K_M."""

from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from tianyi.models.comfy_video import image_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_ltx import ancestral_sampler
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.ltx_video_combine import save_silent_video
from tianyi.platforms.Ascend_910B.ltxv import input_image, load_workflow


def attention(sdpa, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
    if min(q.size(-2), k.size(-2)) <= 16384 or dropout_p or is_causal:
        return sdpa(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            **kwargs,
        )

    # The refinement pass needs all keys and values for each block of queries.
    blocks = []
    for start in range(0, q.size(-2), 512):
        rows = slice(start, start + 512)
        mask = attn_mask
        if mask is not None and mask.size(-2) != 1:
            mask = mask[..., rows, :]
        blocks.append(sdpa(q[..., rows, :], k, v, attn_mask=mask, **kwargs))
    return torch.cat(blocks, dim=-2)


def resize(image, width, height, keep_proportion, upscale_method, divisible_by, crop):
    from comfy.utils import common_upscale

    if keep_proportion:
        h, w = image.shape[1:3]
        scale = min(width / w, height / h)
        width, height = round(w * scale), round(h * scale)
    width -= width % divisible_by
    height -= height % divisible_by
    pixels = common_upscale(image.movedim(-1, 1), width, height, upscale_method, crop)
    return pixels.movedim(1, -1), width, height


def workflow_nodes(lookup):
    from gguf_nodes import NODE_CLASS_MAPPINGS as gguf
    from ltx_distilled.nodes_registry import NODE_CLASS_MAPPINGS as ltx

    for module in (
        "easy_samplers",
        "stg",
        "film_grain",
        "latent_upsampler",
        "tiled_sampler",
    ):
        import_module(f"ltx_distilled.{module}")

    def resolve(name):
        if name in gguf:
            return gguf[name]
        if name in ltx:
            return ltx[name]
        return lookup(name)

    return resolve


@torch.inference_mode()
def main():
    requests = image_requests(__doc__)
    use_fp32()
    with TemporaryDirectory() as directory, cpu_generator():
        work = Path(directory)
        graph, lookup = load_workflow(work, "ltxv_098_distilled_q4_k_m")
        import comfy.k_diffusion.sampling as sampling
        import comfy.ops

        resolve = workflow_nodes(lookup)
        sdpa = partial(attention, comfy.ops.scaled_dot_product_attention)
        models = {}
        handlers = {
            "ImageResizeKJ": resize,
            "StringToFloatList": lambda string: (
                [float(x) for x in string.split(",")],
            ),
            "FloatToSigmas": lambda float_list: (
                torch.tensor(float_list, dtype=torch.float32),
            ),
        }
        options = graph["1599"]["inputs"]
        with (
            patch.object(comfy.ops, "scaled_dot_product_attention", sdpa),
            patch.object(sampling, "default_noise_sampler", ancestral_sampler),
        ):
            for index, row in enumerate(requests):
                graph["1206"]["inputs"]["image"] = input_image(work, row, index)
                graph["6"]["inputs"]["text"] = row["prompt"]
                # Node 1598 keeps the refinement seed from the workflow.
                graph["1507"]["inputs"]["noise_seed"] = row["seed"]
                frames = render_frames(
                    graph,
                    resolve,
                    models,
                    save_node="1599",
                    handlers=handlers,
                    cache_keys=("38", "1828"),
                )
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                save_silent_video(
                    frames,
                    output,
                    options["frame_rate"],
                    pix_fmt=options["pix_fmt"],
                    crf=options["crf"],
                )


if __name__ == "__main__":
    main()
