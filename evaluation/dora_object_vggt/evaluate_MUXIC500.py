"""Evaluate ObjectVGGT camera rotation on Dora-5 with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/object_vggt/dora5"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/dora-render:/opt/tianyi/vace-preview",
    }
    evaluator = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "--bash",
        "-c",
        'PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 exec python3 -B "$@"',
        "python3",
        "-m",
        "evaluation.dora_object_vggt.evaluate",
    ]
    subprocess.run(
        [*evaluator, "prepare", "--work-dir", "/outputs"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/object_vggt/run.sh",
            "--requests",
            "/outputs/requests.json",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluator, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
