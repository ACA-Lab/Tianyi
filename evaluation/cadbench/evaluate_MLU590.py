"""Generate CADBench scripts on MLU590 and check them in Blender 4.0.2."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import ROOT, evaluate, execute_script


def run_blender(script):
    image = os.environ.get("TIANYI_MLU_IMAGE") or "tianyi:mlu590-comfyui"
    blender = [
        "--user",
        "65534:65534",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONPATH=",
        "--entrypoint",
        "/opt/tianyi/blender/blender",
        image,
    ]
    # Give the unprivileged Blender user a readable copy even with a strict umask.
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "script.py"
        source.write_bytes(script.read_bytes())
        source.chmod(0o444)
        return execute_script(source, blender)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["blenderllm"], default="blenderllm")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    output = args.output_dir or ROOT / "outputs" / args.model / "cadbench-mlu590"
    evaluate(output.resolve(), runner, run_blender)


if __name__ == "__main__":
    main()
