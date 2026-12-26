"""Generate and score the five DAVIS directional relighting clips on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.davis_relight.evaluate import ROOT

MODULE = "evaluation.davis_relight.evaluate_MUXIC500"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_relight"], required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/ltx23_relight/davis_relight_muxic500",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepared = output / "prepared.json"
    if args.prepare_only:
        from evaluation.davis_relight.data import prepare_cases

        prepared.write_text(json.dumps(prepare_cases(output, avx2=True), default=str))
        return
    if args.generate_only:
        from evaluation.davis_relight.generate import generate
        from tianyi.platforms.MUXI_C500.ltx23_relight.infer import SERVER_ARGS

        cases = json.loads(prepared.read_text())
        for case in cases:
            case["output"] = Path(case["output"])
        generate(output, server_args=SERVER_ARGS, cases=cases)
        return

    launcher = ROOT / "scripts/run_muxic500.sh"
    command = ["-m", MODULE, "--model", args.model, "--output-dir", "/outputs"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/finegrain-placement/deps"
    subprocess.run(
        [
            launcher,
            "--cpu",
            "--bash",
            "-c",
            'export PATH="/opt/tianyi/ffmpeg44/bin:$PATH"; '
            "export NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL; "
            'exec python3 -B "$@"',
            "davis-prepare",
            *command,
            "--prepare-only",
        ],
        env=env,
        check=True,
    )
    env.update(
        TIANYI_COMFY_ROOT="/opt/ComfyUI-0.37",
        TIANYI_MUXI_PYTHONPATH="/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui",
        PYTORCH_ENABLE_SAME_RAND_A100="1",
    )
    subprocess.run([launcher, *command, "--generate-only"], env=env, check=True)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/seine/deps:/opt/tianyi/liveportrait/deps"
    )
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.davis_relight.score",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
