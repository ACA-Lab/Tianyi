"""Run the 50-image ImgEdit protocol on MLU590."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"
MODELS = ROOT / "tianyi/platforms/MLU_590"


def main(benchmark="imgedit", description=__doc__, settings=None, dataset_options=()):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    launcher = MODELS / args.model / "run.sh"
    if not launcher.is_file():
        parser.error(f"Model {args.model!r} has no MLU590 inference entry")
    config = launcher.with_name("config.json")
    options = json.loads(config.read_text()) if config.is_file() else {}
    if "imgedit_judge" in options:
        judge = options["imgedit_judge"]
    elif options.get("imgedit_sdpa_judge"):
        judge = "--imgedit-sdpa"
    else:
        judge = "--imgedit-fast" if options.get("imgedit_fast_judge") else "--imgedit"
    score = [CONTAINER, judge, "-m", "evaluation.imgedit._judge_MLU590"]
    if options.get("imgedit_slow_processor"):
        score.append("--slow-processor")
    if options.get("imgedit_slow_image_processor"):
        score.append("--slow-image-processor")
    if options.get("imgedit_host_vision"):
        score.append("--host-vision")

    from evaluation.imgedit._benchmark import EXCLUSIONS

    excluded = EXCLUSIONS.get(args.model, ()) if benchmark == "imgedit" else ()
    count = 50 - len(excluded)
    output = (
        args.output_dir or Path("outputs") / args.model
    ) / f"{benchmark}{count}-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    prepare = [
        CONTAINER,
        *dataset_options,
        "-m",
        f"evaluation.{benchmark}._benchmark",
        "50",
    ]
    if benchmark == "imgedit":
        settings = settings or "imgedit_instructions.json"
    if settings:
        instructions = Path("tianyi/models") / args.model / settings
        if (ROOT / instructions).is_file():
            prepare.append((ROOT / instructions).relative_to(ROOT))
    sources = Path("evaluation", benchmark, "source_descriptions", f"{args.model}.json")
    if (ROOT / sources).is_file():
        prepare.extend(["--source-descriptions", sources])

    if benchmark == "imgedit" and options.get("imgedit_v2_2"):
        prepare.append("--v2-2")
    if excluded:
        prepare.extend(["--exclude", *map(str, excluded)])
    subprocess.run(prepare, env=env, check=True)
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    if judge == "a100":
        print("On the A100 host, run from the repository root")
        print(
            f'TIANYI_OUTPUT_DIR="$(realpath {shlex.quote(str(output))})" '
            "scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge"
        )
        return
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
