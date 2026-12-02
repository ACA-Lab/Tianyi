import argparse
import json
from importlib import import_module
from pathlib import Path

from torch.hub import download_url_to_file, get_dir

PROMPTS_URL = (
    "https://raw.githubusercontent.com/djghosh13/geneval/"
    "af4902f24d3ca90ebbb446dd9891a59e0f82725f/prompts/evaluation_metadata.jsonl"
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate one image per GenEval prompt."
    )
    parser.add_argument(
        "--model", required=True, help="Model directory under tianyi/models"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()

    metadata = Path(get_dir()) / "geneval-af4902f" / "evaluation_metadata.jsonl"
    if not metadata.exists():
        metadata.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(PROMPTS_URL, str(metadata), hash_prefix="5c48e081")
    prompts = metadata.read_text().splitlines()
    if not 1 <= args.count <= len(prompts):
        parser.error(f"--count must be between 1 and {len(prompts)}")

    model = import_module(f"tianyi.models.{args.model}.infer")
    config = json.loads(Path(model.__file__).with_name("config.json").read_text())
    pipe = model.load_pipeline(config)
    for index, row in enumerate(prompts[: args.count]):
        record = json.loads(row)
        folder = args.output_dir / f"{index:05d}"
        image = model.generate_image(
            pipe, record["prompt"], seed=42 + index, **config["sampling"]
        )
        (folder / "samples").mkdir(parents=True, exist_ok=True)
        image.save(folder / "samples/00000.png")
        (folder / "metadata.jsonl").write_text(row + "\n")


if __name__ == "__main__":
    main()
