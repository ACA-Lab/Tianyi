"""Predict trajectories from video start frames and sparse motion conditions."""

import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from zipmo.planner import ZipMoPlanner_Sparse
from zipmo.vae import ZipMoVAE

POKE_COUNTS = (1, 2, 4, 8, 16)


def load_planner(device):
    checkpoint = hf_hub_download(
        "CompVis/ZipMo",
        "zipmo_planner_sparse.safetensors",
        revision="249d553f739303b4fa29dbe7db6a89ec632225dc",
    )
    planner = ZipMoPlanner_Sparse(vae=ZipMoVAE())
    planner.load_state_dict(load_file(checkpoint), strict=True)
    planner.cfg_scale = 1.0
    return planner.eval().to(device, dtype=torch.bfloat16)


@torch.no_grad()
def sample_tracks(planner, frame, tracks, samples, seed, device, draw):
    queries = tracks[:, 0].clone()
    conditions = tracks.to(device, dtype=torch.bfloat16).expand(samples, -1, -1, -1)
    start, end = conditions[:, :, 0], conditions[:, :, -1]
    conditions = torch.cat((start, end, torch.ones_like(end[..., :1])), dim=-1)
    frame = frame.expand(samples, -1, -1, -1).to(device, dtype=torch.bfloat16)
    result = {"gt": {"tracks": tracks, "queries": queries}}
    for count in POKE_COUNTS:
        noise = draw(samples, seed)
        torch.manual_seed(seed)
        query = torch.cat((queries, torch.rand_like(queries) * 2 - 1))
        query = query.expand(samples, -1, -1).to(device, dtype=torch.bfloat16)
        with torch.autocast(device, dtype=torch.bfloat16):
            prediction = planner.sample(
                noise,
                points_per_traj=64,
                query_pos=query,
                track_conds=conditions[:, :count],
                start_frame=frame,
                sample_steps=50,
            )[:, : len(queries)]
        result[f"zipmo-{count}_pokes"] = {
            "tracks": list(prediction.float().cpu().unbind())
        }
    return result


def initial_noise(samples, seed):
    generator = torch.Generator("cuda").manual_seed(seed)
    return torch.randn(
        samples, 256, 16, device="cuda", dtype=torch.bfloat16, generator=generator
    )


def first_frame(path):
    from torchvision.io import read_video

    video, _, _ = read_video(str(path), pts_unit="sec")
    return video[0]


def main(device="cuda", draw=initial_noise, decode=first_frame):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument(
        "--tracks", type=Path, required=True, help="Named inputs in ZipMo track format"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    inputs = torch.load(args.tracks, map_location="cpu", weights_only=True)
    planner = load_planner(device)
    results = {}
    for name, inputs_for_video in inputs.items():
        frame = (
            decode(args.video_dir / f"original-{name}.mp4").float() / 255.0 * 2.0 - 1.0
        )
        results[name] = sample_tracks(
            planner,
            frame,
            inputs_for_video["tracks"].float(),
            args.samples,
            args.seed,
            device,
            draw,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(results, args.output)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
