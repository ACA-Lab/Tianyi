"""Generate and score the 15 WBench first turns on MetaX C500."""

import os
import subprocess

from tianyi.platforms.MUXI_C500.hunyuan_gamecraft.infer import ROOT, run_gamecraft


def main():
    output = "/outputs/hunyuan-gamecraft-wbench"
    run_gamecraft("evaluation.wbench_navigation.generate", "--output", output)
    subprocess.run(
        [
            "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'export XFORMERS_DISABLED=1 && exec python3 -B -m "$@"',
            "wbench",
            "evaluation.wbench_navigation.evaluate",
            "--output",
            output,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "TIANYI_MUXI_OMP_NUM_THREADS": "3",
            "TIANYI_MUXI_PYTHONPATH": (
                "/workspace:/opt/tianyi/wbench:/opt/tianyi/wbench/deps:"
                "/opt/megasam-base:/opt/megasam-base/droid_slam:"
                "/opt/megasam-base/thirdparty/lietorch"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
