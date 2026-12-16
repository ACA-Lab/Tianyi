"""Evaluate reconstruction on the HY3D-Bench test object with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHONPATHS = {
    "direct3d_s2": "/opt/tianyi/direct3d-s2:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51",
    "hunyuan3d_2mini_turbo": "/opt/tianyi/hunyuan3d2:/opt/tianyi/hunyuan3d2/deps",
    "hunyuan3d_2mv": "/opt/tianyi/hunyuan3d2:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps",
    "hy3d_bench_2048": "/opt/tianyi/hy3d-bench:/opt/tianyi/hunyuan3d-omni/deps:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps",
    "manifold": "/opt/tianyi/manifold:/opt/tianyi/meshcoder/deps:/opt/tianyi/trellis-muxic500/deps",
    "michelangelo": ":".join(
        (
            "/opt/tianyi/michelangelo",
            "/opt/tianyi/michelangelo/deps",
            "/opt/tianyi/diffree/deps",
            "/opt/tianyi/qwen-edit-sdpa",
            "/opt/tianyi/diffusers-0.37",
        )
    ),
    "partcrafter": "/opt/tianyi/partcrafter:/opt/tianyi/partcrafter/deps:/opt/tianyi/diffusers-0.37:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps",
    "trellis_image_large": "/opt/tianyi/trellis-muxic500:/opt/tianyi/meshcoder/deps:/opt/tianyi/trellis-muxic500/deps",
    "trellis_normal": "/opt/tianyi/trellis-muxic500:/opt/tianyi/trellis-muxic500/deps",
    "triposg": ":".join(
        (
            "/opt/tianyi/triposg",
            "/opt/tianyi/triposg/scripts",
            "/opt/tianyi/triposg/deps",
            "/opt/tianyi/diffusers-0.37",
        )
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PYTHONPATHS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "hy3d_test_object_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": PYTHONPATHS[args.model],
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    if args.model in {"direct3d_s2", "partcrafter"}:
        env["PYTORCH_ENABLE_SAME_RAND_A100"] = "1"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.hy3d_test_object.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            *(["--platform", "MUXI_C500"] if args.model != "michelangelo" else []),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
