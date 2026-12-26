"""Evaluate the Bernini-R-S2V author demo on MetaX C500."""

import os

from evaluation.bernini_s2v_vbench.evaluate import ROOT, main

if __name__ == "__main__":
    runner = ROOT / "scripts/run_muxic500.sh"
    os.environ["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    main(
        prepare_command=(
            runner,
            "--cpu",
            "--bash",
            "-c",
            'PATH="/opt/tianyi/ffmpeg42/bin:$PATH" exec python3 -m evaluation.bernini_s2v_vbench._prepare',
        ),
        generate_command=(ROOT / "tianyi/platforms/MUXI_C500/bernini_r_s2v/run.sh",),
        score_command=(
            runner,
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--device",
            "cpu",
        ),
        output_name="vbench-muxic500",
    )
