import argparse
import json
import subprocess
import sys
from pathlib import Path

from evaluation.ominicontrol_gso30.evaluate import FIXTURES, prepare, score

PROMPT = (
    "A clean studio product photograph of the same object from the reference image, "
    "centered on a pure white background with soft even lighting, no additional objects."
)


def main(*, inference_module="tianyi.models.zenctrl.infer", gallery_device="cpu"):
    parser = argparse.ArgumentParser(
        description="Evaluate ZenCtrl identity retrieval on the frozen GSO-30 set."
    )
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Score the 30 existing generated images.",
    )
    args = parser.parse_args()

    fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
    fixtures["prompt"] = PROMPT
    work = args.work_dir
    prepare(work, fixtures)
    if not args.score_only:
        requests = [
            row
            for index in range(2)
            for row in json.loads(
                (work / f"requests_{index}.json").read_text(encoding="utf-8")
            )
        ]
        manifest = work / "requests.json"
        manifest.write_text(json.dumps(requests, indent=2) + "\n", encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                inference_module,
                "--requests",
                str(manifest),
            ],
            check=True,
        )

    metrics = score(work, fixtures, gallery_device=gallery_device)
    (work / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in metrics.items() if key != "per_query"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
