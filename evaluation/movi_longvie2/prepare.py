"""Recreate the frozen RGB, depth and pointmap inputs for LongVie2."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import decord
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from models.vda.video_depth_anything.video_depth import VideoDepthAnything

from evaluation.movi_longvie2.trackmap import mesh_catalog, render_tracks

FIXTURES = Path(__file__).with_name("fixtures.json")
RGB_FILTER = "select='not(mod(n,6))+eq(n,479)',scale=832:832:flags=lanczos,crop=832:480:0:176,setsar=1,setpts=N/(16*TB)"
DEPTH_MODEL = "depth-anything/Video-Depth-Anything-Small"
DEPTH_REVISION = "256875362cff76724b920335dfb4b29dd611f66e"


def encode(path, frames, crf, size=(832, 480)):
    width, height = size
    with subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            "16",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        try:
            for frame in frames:
                encoder.stdin.write(frame.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, encoder.args)


def annotations(row):
    indices = np.rint(np.linspace(0, row["num_frames"] - 1, 81)).astype(int)
    return {
        "camera": row["camera"],
        "shape": row["shape"],
        "size": row["size"],
        "positions": [row["positions"][index] for index in indices],
        "quaternions": [row["quaternions"][index] for index in indices],
    }


def prepare_rgb(source, folder):
    rgb = folder / "rgb_input_81f.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            source,
            "-vf",
            RGB_FILTER,
            "-vsync",
            "0",
            "-r",
            "16",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            rgb,
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            rgb,
            "-frames:v",
            "1",
            folder / "first.png",
        ],
        check=True,
    )
    return rgb


def prepare_depth(model, source, output, device):
    reader = decord.VideoReader(str(source))
    frames = reader.get_batch(list(range(len(reader)))).asnumpy()
    depth_list, _ = model.infer_video_depth(
        frames, reader.get_avg_fps(), input_size=518, device=device
    )
    depth = np.stack(depth_list)[:81]
    low, high = np.percentile(depth, [5, 95])
    if len(depth) != 81 or not np.isfinite(depth).all() or high <= low:
        raise ValueError(f"Invalid depth sequence for {source}")
    gray = ((high - depth.clip(low, high)) / (high - low) * 255).astype(np.uint8)
    encode(output, (np.repeat(frame[..., None], 3, axis=2) for frame in gray), 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mlu"), default="cuda")
    args = parser.parse_args()
    if args.device == "mlu":
        from tianyi.platforms.MLU_590.precision import set_precision

        set_precision()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    fixture = json.loads(FIXTURES.read_text())
    hub = {
        "repo_id": fixture["repo_id"],
        "revision": fixture["revision"],
        "repo_type": "dataset",
    }
    rows = pq.read_table(
        hf_hub_download(filename=fixture["split"], **hub),
        columns=[
            "scene",
            "num_frames",
            "shape",
            "size",
            "camera",
            "positions",
            "quaternions",
        ],
    ).to_pylist()
    meshes = mesh_catalog(hf_hub_download(filename=fixture["meshes"], **hub))
    checkpoint = hf_hub_download(
        DEPTH_MODEL, "video_depth_anything_vits.pth", revision=DEPTH_REVISION
    )
    depth = VideoDepthAnything(
        encoder="vits", features=64, out_channels=[48, 96, 192, 384]
    )
    depth.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    depth = depth.to(args.device).eval()

    requests = []
    for case in fixture["cases"]:
        scene = case["scene"]
        row = rows[case["test_row_index"]]
        source = Path(hf_hub_download(filename=case["video_path"], **hub))
        if (
            row["scene"] != scene
            or hashlib.sha256(source.read_bytes()).hexdigest() != case["sha256"]
        ):
            raise ValueError(f"Frozen MOVi source differs for {scene}")
        folder = output / "inputs" / scene
        folder.mkdir(parents=True, exist_ok=True)
        rgb = prepare_rgb(source, folder)
        depth_path = folder / "depth_00.mp4"
        track_path = folder / "track_00.mp4"
        prepare_depth(depth, rgb, depth_path, args.device)
        encode(track_path, render_tracks(annotations(row), meshes), 12)
        requests.append(
            {
                "image": str(folder / "first.png"),
                "depth": str(depth_path),
                "track": str(track_path),
                "prompt": case["prompt"],
                "seed": case["seed"],
                "output": str(output / "generated" / f"{scene}.mp4"),
            }
        )
    (output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


if __name__ == "__main__":
    main()
