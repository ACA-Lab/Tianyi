"""Generate a 25-frame video with calcuis Mochi FP8 on Ascend 910B."""

import json
import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.calcuis_mochi_fp8.infer import encode_rgb
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import save_animation, wan_workspace


def cast_fp8(cast, weight, dtype=None, *args, **kwargs):
    if weight.dtype == torch.float8_e4m3fn and dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        # Transfer the bytes unchanged. The 910B cannot cast E4M3FN directly.
        if weight.device.type == "npu":
            weight = weight.view(torch.uint8).cpu().view(weight.dtype)
        weight = weight.to(dtype)
    return cast(weight, dtype, *args, **kwargs)


def joint_attention(q, k, v, heads, *, skip_reshape, transformer_options):
    # Keep the full key sequence in every softmax and limit the FP32 score matrix.
    keys = k.float().transpose(-1, -2)
    values = v.float()
    scale = 1 / math.sqrt(q.size(-1))
    chunks = []
    for queries in q.split(512, dim=2):
        scores = (queries.float() @ keys) * scale
        chunks.append((scores.softmax(dim=-1) @ values).to(q.dtype))
    output = torch.cat(chunks, dim=2)
    return output.transpose(1, 2).reshape(q.size(0), -1, heads * q.size(-1))


def encode_video(webp, target, fps):
    encode_rgb([webp], target)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models/calcuis_mochi_fp8"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    with wan_workspace(config) as (work, nodes):
        import comfy.model_management as mm
        from comfy.ldm.genmo.joint_model import asymm_models_joint as joint
        from comfy_extras.nodes_mochi import EmptyMochiLatentVideo

        with (
            patch.object(mm, "cast_to", partial(cast_fp8, mm.cast_to)),
            patch.object(joint, "optimized_attention", joint_attention),
        ):
            models = {
                "37": nodes.UNETLoader().load_unet(**graph["37"]["inputs"]),
                "43": nodes.CLIPLoader().load_clip(**graph["43"]["inputs"]),
                "39": nodes.VAELoader().load_vae(**graph["39"]["inputs"]),
            }
            models["7"] = nodes.CLIPTextEncode().encode(
                models["43"][0], graph["7"]["inputs"]["text"]
            )
            for row in requests:
                graph["6"]["inputs"]["text"] = row["prompt"]
                graph["3"]["inputs"]["seed"] = row["seed"]
                frames = render_frames(
                    graph,
                    lambda name: getattr(nodes, name),
                    models,
                    save_node="28",
                    handlers={"EmptyMochiLatentVideo": EmptyMochiLatentVideo.execute},
                )
                target = Path(row["output"])
                target.parent.mkdir(parents=True, exist_ok=True)
                save_animation(
                    frames, graph["28"]["inputs"], work / "output", encode_video, target
                )


if __name__ == "__main__":
    main()
