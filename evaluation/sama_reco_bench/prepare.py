"""Fetch the 20 ReCo-Bench sources and write one edit request per clip."""

import json
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(output):
    from huggingface_hub import snapshot_download

    from evaluation.zip_members import file_hash

    rows = json.loads(FIXTURES.read_text())
    sources = {row["source_video"]: row["source_sha256"] for row in rows}
    data = Path(
        snapshot_download(
            "HiDream-ai/ReCo-Bench",
            repo_type="dataset",
            revision="e651511cd5ae39a493822755331613c77135c6a5",
            allow_patterns=list(sources),
        )
    )
    for name, expected in sources.items():
        if file_hash(data / name) != expected:
            raise ValueError(
                f"ReCo-Bench source differs from the evaluated file: {name}"
            )
    requests = [
        dict(
            source=str(data / row["source_video"]),
            prompt=row["prompt"],
            seed=row["seed"],
            output=str(output / "videos" / f"{row['case_position']:03d}.mp4"),
        )
        for row in rows
    ]
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
