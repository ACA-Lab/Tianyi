"""Generate and score the frozen CREMA-D clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.cremad_syncnet.evaluate import MODELS, ROOT

# Limit x264 to the AVX2 path used for the C500 replay of these clips.
X264_AVX2 = frozenset(
    """
    1010_IEO_FEA_HI 1010_WSI_SAD_XX 1013_IEO_SAD_HI 1013_ITS_DIS_XX
    1013_IWL_DIS_XX 1013_MTI_NEU_XX 1037_WSI_DIS_XX 1040_ITS_DIS_XX
    1040_IWW_DIS_XX 1045_DFA_FEA_XX 1045_IEO_ANG_HI 1045_ITS_NEU_XX
    1047_ITH_FEA_XX 1047_ITS_ANG_XX 1048_WSI_FEA_XX 1065_IWL_SAD_XX
    1071_IWW_ANG_XX 1073_ITS_FEA_XX 1084_ITH_NEU_XX 1084_IWW_HAP_XX
    1084_MTI_SAD_XX 1086_IEO_ANG_LO 1086_WSI_ANG_XX 1088_IEO_ANG_HI
    1088_TAI_FEA_XX 1088_WSI_NEU_XX 1088_WSI_SAD_XX
    """.split()
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, default="bytedance")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    model, _ = MODELS[args.variant]
    output = args.output_dir or ROOT / "outputs" / model / "cremad-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [
                launcher,
                "--cpu",
                "-c",
                "from pathlib import Path; "
                "from evaluation.cremad_syncnet.prepare import main; "
                "from evaluation.cremad_syncnet.evaluate_MUXIC500 import X264_AVX2; "
                "main(Path('/outputs'), x264_avx2=X264_AVX2)",
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / model / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            check=True,
            env=env,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/latentsync:/opt/tianyi/latentsync/deps:/opt/tianyi/transformers-4.51:"
        "/opt/tianyi/vace-preview:/opt/tianyi/gigatime/deps:/opt/tianyi/da3:/opt/tianyi/stream-diffvsr/deps"
    )
    if args.variant == "chunyu":
        score = ("--cpu", "-m", "evaluation.cremad_syncnet.score", "--device", "cpu")
    else:
        score = (
            "--bash",
            "-c",
            'export PATH="/opt/maca/ffmpeg/bin:$PATH"; '
            'export LD_LIBRARY_PATH="/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib:$LD_LIBRARY_PATH"; '
            "exec python3 -B -m evaluation.cremad_syncnet.score",
        )
    subprocess.run([launcher, *score], check=True, env=env)


if __name__ == "__main__":
    main()
