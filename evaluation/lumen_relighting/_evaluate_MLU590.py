"""Run and score one Lumen relighting example inside the MLU590 image."""

import json
from pathlib import Path

from evaluation.lumen_relighting.evaluate import prepare, score
from tianyi.models.lumen.infer import relight

PROMPT = "一个人, 在室内, 卧室, 白天, 阳光从窗户照射进来, 洒在屋子里的床上"


def main():
    work_dir = Path("/outputs")
    prepare(work_dir)
    relight(
        work_dir / "source.mp4",
        work_dir / "mask.mp4",
        PROMPT,
        seed=42,
        output=work_dir / "generated.mp4",
        device="mlu:0",
    )
    metrics = json.dumps(score(work_dir), indent=2, allow_nan=False)
    (work_dir / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
