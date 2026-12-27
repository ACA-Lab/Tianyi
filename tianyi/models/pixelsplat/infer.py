"""Render target views from a pixelSplat dataset and view-selection index."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/pixelsplat")
AUTHOR_INDEX = SOURCE / "assets/evaluation_index_re10k.json"


def render(dataset, output, index=AUTHOR_INDEX, *, module="src.main"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    output = output.resolve()
    subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "+experiment=re10k",
            "mode=test",
            "dataset/view_sampler=evaluation",
            f"dataset.view_sampler.index_path={index.resolve()}",
            f"dataset.roots=[{dataset.resolve()}]",
            f"checkpointing.load={checkpoint}",
            f"test.output_path={output}",
            f"hydra.run.dir={output / 'run'}",
            "data_loader.test.num_workers=0",
        ],
        cwd=SOURCE,
        check=True,
    )


def main(renderer=render):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--index", type=Path, default=AUTHOR_INDEX)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    renderer(args.dataset, args.output_dir, args.index)


if __name__ == "__main__":
    main()
