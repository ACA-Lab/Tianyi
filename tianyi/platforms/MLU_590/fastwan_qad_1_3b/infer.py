"""Generate 81-frame clips with dense FastWan QAD and the TAEHV decoder."""

import json
from pathlib import Path
from unittest.mock import patch

import imageio
import torch
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from huggingface_hub import hf_hub_download, snapshot_download
from taehv import TAEHV
from torch.linalg import solve
from transformers import AutoTokenizer

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.fastwan_qad_1_3b.dense import (
    DenseWan,
    encode_prompt,
    load_weights,
)
from tianyi.platforms.MLU_590.precision import set_precision


def solve_coefficients(matrix, rhs):
    return solve(matrix.cpu(), rhs.cpu()).to(rhs.device)


def sample(dit, context, seed, sampling):
    scheduler = FlowUniPCMultistepScheduler(shift=3.0)
    scheduler.set_timesteps(sampling["num_inference_steps"], device=context.device)
    frames = (sampling["num_frames"] - 1) // 4 + 1
    noise = torch.randn(
        1,
        16,
        frames,
        sampling["height"] // 8,
        sampling["width"] // 8,
        device="cpu",
        generator=torch.Generator("cpu").manual_seed(seed),
        dtype=context.dtype,
    )
    latents = noise.to(context.device)
    for t in scheduler.timesteps:
        model_input = scheduler.scale_model_input(latents, t)
        prediction = dit(model_input, context, t.repeat(1))
        with patch("torch.linalg.solve", solve_coefficients):
            latents = scheduler.step(prediction, t, latents, return_dict=False)[0]
    return latents


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = Path(__file__).resolve().parents[3] / "models/fastwan_qad_1_3b/config.json"
    config = json.loads(config.read_text())
    sampling = config["sampling"]
    if sampling["guidance_scale"] != 1.0:
        raise ValueError("FastWan QAD uses one conditional pass per step")
    device = torch.device("mlu:0")
    set_precision()
    torch.set_num_threads(8)
    root = Path(snapshot_download(**config["checkpoint"]))
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    encoder = load_weights(root / "text_encoder", device)
    dit = DenseWan(load_weights(root / "transformer", device))
    decoder = TAEHV(checkpoint_path=hf_hub_download(**config["decoder"]))
    decoder.to(device, torch.float16).eval()
    for row in requests:
        tokens = tokenizer(
            [row["prompt"]],
            max_length=512,
            truncation=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        context = encode_prompt(encoder, tokens.to(device))
        latents = sample(dit, context, row["seed"], sampling)
        # TAEHV takes normalized Wan latents in B,T,C,H,W order.
        video = decoder.decode_video(
            latents.transpose(1, 2).half(), parallel=True, show_progress_bar=False
        )
        frames = (video[0].clamp(0, 1) * 255).byte().permute(0, 2, 3, 1)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            str(output), frames.cpu().numpy(), fps=sampling["fps"], format="mp4"
        )


if __name__ == "__main__":
    main()
