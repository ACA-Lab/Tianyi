"""Connect the first and last 16 frames of a 97-frame video window."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import interpolate

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output
from tianyi.models.ltx23_mergegreen.frames import FRAME_COUNT, MASK, select_frames

MODEL = Path(__file__).resolve().parent


def resize(frame, size):
    rgb = torch.from_numpy(frame.astype(np.float32) / 255.0)
    return (
        interpolate(
            rgb.movedim(-1, 0).unsqueeze(0),
            size=size,
            mode="bilinear",
            align_corners=False,
        )[0]
        .movedim(0, -1)
        .numpy()
    )


def prepare_guide(video, indices, size):
    if len(indices) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} source frame indices")
    visible = indices[: MASK.start] + indices[MASK.stop :]
    selected = select_frames(video, visible)
    first, source = next(selected)
    frames = {first: resize(source, size)}
    frames.update((i, resize(frame, size)) for i, frame in selected)
    green = np.empty_like(source)
    green[:] = (0, 191, 0)
    guide = np.empty((FRAME_COUNT, *size, 3), dtype=np.float32)
    guide[MASK] = resize(green, size)
    for position in (*range(MASK.start), *range(MASK.stop, FRAME_COUNT)):
        guide[position] = frames[indices[position]]
    return guide


def infer(requests, prepare_server=None, *, extra_server_args=()):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    canvas = graph["8"]["inputs"]
    size = canvas["height"], canvas["width"]
    with TemporaryDirectory(prefix="mergegreen-") as tmp:
        work = Path(tmp)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        if prepare_server:
            prepare_server(work, config)
        with comfy_server(work, [*config["server_args"], *extra_server_args]) as server:
            for index, request in enumerate(requests):
                name = f"guide-{index}.npy"
                guide = work / "input" / name
                frames = request.get("frames", list(range(FRAME_COUNT)))
                np.save(guide, prepare_guide(request["video"], frames, size))
                graph["24"]["inputs"]["file"] = name
                graph["5"]["inputs"]["text"] = request["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"mergegreen-{index}"
                save_output(server, work, graph, request["output"])
                guide.unlink()


def main(prepare_server=None, *, extra_server_args=()):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.prompt and args.output:
        requests = [vars(args)]
    else:
        parser.error("--video requires --prompt and --output")
    infer(requests, prepare_server, extra_server_args=extra_server_args)


if __name__ == "__main__":
    main()
