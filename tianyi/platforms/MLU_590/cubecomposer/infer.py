"""Generate 3K panoramas and their six cubemap faces with CubeComposer."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.platforms.MLU_590.precision import set_precision

SOURCE = Path("/opt/tianyi/cubecomposer")
TRAJECTORY = SOURCE / "assets/trajectory_rotation_fov90_2wp_20samples.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()

    trajectory = json.loads(args.trajectory.read_text())
    samples = trajectory["trajectories"]
    if not 0 <= args.shard < args.shards <= len(samples):
        parser.error("Specify a valid shard number and at least one video per shard")
    for i, sample in enumerate(samples):
        sample["seed"] = args.seed + i

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = snapshot_download(**config["base"])
    model = Path(snapshot_download(**config["checkpoint"])) / "cubecomposer-3k"
    set_precision()
    import run

    with TemporaryDirectory() as directory:
        work = Path(directory)
        cache = work / config["base"]["repo_id"]
        cache.parent.mkdir()
        cache.symlink_to(base, target_is_directory=True)
        path = work / "trajectory.json"
        path.write_text(json.dumps(trajectory))
        order = work / "sample_order.json"
        order.write_text(json.dumps({"video_ids": [s["video_id"] for s in samples]}))
        os.environ["CUBECOMPOSER_SAMPLE_ORDER_JSON"] = str(order)
        sys.argv = [
            str(SOURCE / "run.py"),
            "--base_model_path",
            directory,
            "--args_json",
            str(model / "args.json"),
            "--checkpoint_path",
            str(model / "model.safetensors"),
            "--odv_root_dir",
            str(args.data_root.resolve()),
            "--output_dir",
            str(args.output_dir.resolve()),
            "--num_samples",
            str(len(samples)),
            "--num_inference_steps",
            "15",
            "--cfg_scale",
            "5.0",
            "--save_video_format",
            "mp4",
            "--test_mode",
            "3k",
            "--trajectory_file",
            str(path),
            "--shard",
            str(args.shard),
            "--shards",
            str(args.shards),
        ]
        os.chdir(SOURCE)
        run.main()


if __name__ == "__main__":
    main()
