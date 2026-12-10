"""Generate short LongLive-RAG clips with latent memory on MLU590."""

import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from torchvision.io import write_video

from tianyi.models.video_diffusion import read_requests

from .device import prepare_source
from .loaders import load_generator, load_retrieval_ae, load_text_encoder, load_vae

SOURCE = Path("/opt/tianyi/longlive-rag")
MODEL_CONFIG = Path(__file__).resolve().parents[3] / "models/longlive_rag/config.json"
DEVICE = torch.device("mlu:0")
DTYPE = torch.bfloat16


def make_caches(sampling, dit, frame_tokens):
    cache_tokens = sampling["model_kwargs"]["local_attn_size"] * frame_tokens
    heads = dit["num_heads"]
    head_dim = dit["dim"] // heads
    kv = [
        {
            "k": torch.empty(
                (1, cache_tokens, heads, head_dim), dtype=DTYPE, device=DEVICE
            ),
            "v": torch.empty(
                (1, cache_tokens, heads, head_dim), dtype=DTYPE, device=DEVICE
            ),
            "global_end_index": torch.zeros((1,), dtype=torch.long, device=DEVICE),
            "local_end_index": torch.zeros((1,), dtype=torch.long, device=DEVICE),
            "cpu_k_frames": [],
            "cpu_v_frames": [],
        }
        for _ in range(dit["num_layers"])
    ]
    cross = [
        {
            "k": torch.empty(
                (1, dit["text_len"], heads, head_dim), dtype=DTYPE, device=DEVICE
            ),
            "v": torch.empty(
                (1, dit["text_len"], heads, head_dim), dtype=DTYPE, device=DEVICE
            ),
            "is_init": False,
            "batch_size": 1,
        }
        for _ in range(dit["num_layers"])
    ]
    return kv, cross


def warped_steps(sampling):
    shift = sampling["model_kwargs"]["timestep_shift"]
    sigma = torch.linspace(1, 0, 1001, dtype=torch.float32)[:-1]
    sigma = shift * sigma / (1 + (shift - 1) * sigma)
    indices = [1000 - value for value in sampling["denoising_step_list"]]
    return (sigma * 1000)[torch.tensor(indices)].to(DEVICE)


def generate(model, autoencoder, embedding, seed, sampling, dit, latent_size):
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    latent_frames = sampling["num_output_frames"]
    block = sampling["num_frame_per_block"]
    height, width = latent_size
    frame_tokens = height * width // (dit["patch_size"][1] * dit["patch_size"][2])
    context = [embedding[0].to(DEVICE)]
    params = sampling["model_kwargs"]
    memory_size, recent, sink = (
        params["memory_size"],
        params["recent_exclude"],
        params["sink_size"],
    )
    noise = torch.randn(
        (1, latent_frames, dit["in_dim"], height, width), device=DEVICE, dtype=DTYPE
    )
    output = torch.zeros_like(noise)
    kv, cross = make_caches(sampling, dit, frame_tokens)
    steps = warped_steps(sampling)
    descriptors = []

    for start in range(0, latent_frames, block):
        eligible = max(len(kv[0]["cpu_k_frames"]) - recent, 0)
        memory_indices = None
        if memory_size and eligible > 0 and descriptors:
            keys = torch.stack(descriptors[sink : sink + eligible], dim=1)
            query = descriptors[-1].unsqueeze(1)
            similarities = torch.bmm(
                keys / (keys.norm(dim=-1, keepdim=True) + 1e-8),
                (query / (query.norm(dim=-1, keepdim=True) + 1e-8)).transpose(1, 2),
            ).squeeze(-1)
            memory_indices = torch.topk(
                similarities, k=min(memory_size, eligible), dim=-1
            ).indices
        kwargs = {
            "context": context,
            "seq_len": latent_frames * frame_tokens,
            "kv_cache": kv,
            "crossattn_cache": cross,
            "current_start": start * frame_tokens,
            "memory_indices": memory_indices,
        }
        noisy = noise[:, start : start + block]
        for index, current in enumerate(steps):
            timestep = (
                torch.ones((1, noisy.shape[1]), device=DEVICE, dtype=torch.float32)
                * current
            )
            flow = model(noisy.permute(0, 2, 1, 3, 4), t=timestep, **kwargs).permute(
                0, 2, 1, 3, 4
            )
            sigma = timestep.float().div(1000).view(1, noisy.shape[1], 1, 1, 1)
            clean = (noisy.float() - sigma * flow.float()).to(noisy.dtype)
            if not torch.isfinite(clean).all().item():
                raise RuntimeError(
                    f"Non-finite LongLive-RAG prediction at latent frame {start}"
                )
            if index < len(steps) - 1:
                next_sigma = steps[index + 1].float() / 1000.0
                noisy = (
                    (1 - next_sigma) * clean.float()
                    + next_sigma * torch.randn_like(clean).float()
                ).to(clean.dtype)

        output[:, start : start + block] = clean
        descriptors.extend(
            autoencoder.encode(clean[:, index]).detach() for index in range(block)
        )
        model(
            clean.permute(0, 2, 1, 3, 4),
            t=torch.zeros((1, block), device=DEVICE, dtype=torch.float32),
            **kwargs,
        )
    return output


@torch.inference_mode()
def run(requests, weight_dir, sampling, runtime, expected_frames):
    text_encoder = load_text_encoder(DEVICE)
    embeddings = [
        text_encoder([row["prompt"]])["prompt_embeds"].cpu() for row in requests
    ]
    del text_encoder
    gc.collect()
    torch.mlu.empty_cache()

    dit = runtime["dit"]
    model = load_generator(weight_dir, sampling, dit, DEVICE)
    autoencoder = load_retrieval_ae(weight_dir, DEVICE)
    vae = load_vae(DEVICE)
    for row, embedding in zip(requests, embeddings, strict=True):
        latents = generate(
            model,
            autoencoder,
            embedding,
            int(row["seed"]),
            sampling,
            dit,
            runtime["latent_size"],
        )
        torch.mlu.synchronize(DEVICE)
        decoded = vae.decode_to_pixel_chunk(latents, use_cache=False)
        frames = ((decoded * 0.5 + 0.5).clamp(0, 1) * 255)[0].permute(0, 2, 3, 1)
        if frames.shape[0] != expected_frames:
            raise RuntimeError(
                f"Expected {expected_frames} frames, got {frames.shape[0]}"
            )
        path = Path(row["output"])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(str(path), frames, fps=runtime["fps"])


def main():
    requests = read_requests(__doc__)
    spec = json.loads(MODEL_CONFIG.read_text())
    runtime = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = Path(snapshot_download(**spec["checkpoint"])).resolve() / "checkpoints"
    wan = Path(snapshot_download(**spec["wan"])).resolve()
    workdir = Path.cwd()
    torch.mlu.set_device(DEVICE)
    prepare_source(SOURCE, DEVICE)
    with TemporaryDirectory(prefix="longlive-rag-") as name:
        work = Path(name)
        (work / "wan_models").mkdir()
        (work / "wan_models" / spec["sampling"]["model_name"]).symlink_to(wan)
        requests = [
            {**row, "output": str(Path(row["output"]).resolve())} for row in requests
        ]
        os.chdir(work)
        try:
            run(
                requests,
                weights,
                spec["sampling"],
                runtime,
                spec["vbench_decoded_frames"],
            )
        finally:
            os.chdir(workdir)


if __name__ == "__main__":
    main()
