"""Generate the frozen first-turn WBench navigation videos."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.hunyuan_gamecraft.infer import generate

FIXTURES = Path(__file__).with_name("fixtures.json")


def generate_cases(output, *, generate=generate):
    fixture = json.loads(FIXTURES.read_text())
    hub = {
        "repo_id": fixture["repo_id"],
        "revision": fixture["revision"],
        "repo_type": "dataset",
    }
    cases_dir = output / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    requests = []
    for position, entry in enumerate(fixture["cases"]):
        case = json.loads(
            Path(hf_hub_download(filename=entry["case_json"], **hub)).read_text()
        )
        case["interactions"] = case["interactions"][:1]
        image = Path(hf_hub_download(filename=entry["image_path"], **hub))
        if hashlib.sha256(image.read_bytes()).hexdigest() != entry["image_sha256"]:
            raise ValueError(
                f"WBench image differs from the recorded input for case {entry['case_id']}"
            )
        name = f"case_{entry['case_id']}"
        (cases_dir / f"{name}.json").write_text(
            json.dumps(case, ensure_ascii=False, indent=2) + "\n"
        )
        requests.append(
            {
                "action": case["interactions"][0]["action"],
                "image": str(image),
                "output": str(output / "videos" / f"{name}_combined.mp4"),
                "prompt": " ".join(
                    case[field]
                    for field in (
                        "environment_prompt",
                        "character_prompt",
                        "perspective_prompt",
                    )
                ),
                "seed": 42 + position,
            }
        )

    # The reference run initialized the sampler separately for the first clip.
    generate(requests[:1], 42)
    generate(requests[1:], 42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    generate_cases(args.output)


if __name__ == "__main__":
    main()
