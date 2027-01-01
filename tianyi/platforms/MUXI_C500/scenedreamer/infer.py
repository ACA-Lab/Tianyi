"""Render a SceneDreamer landscape on MetaX C500."""

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from imaginaire.config import Config

from tianyi.models.scenedreamer import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=infer.HERE / "landscape.yaml")
    parser.add_argument("--terrain-dir", type=Path)
    args = parser.parse_args()
    spec = json.loads((infer.HERE / "config.json").read_text())
    checkpoint = hf_hub_download(**spec["checkpoint"])
    config = Config(str(args.config))
    output = args.output_dir.resolve()
    if args.terrain_dir:
        output.mkdir(parents=True, exist_ok=True)
        for name in ("heightmap.npy", "semanticmap.png", "treemap.png"):
            shutil.copyfile(args.terrain_dir / name, output / name)
    infer.generate(
        config,
        checkpoint,
        args.seed,
        output,
        reuse_terrain=args.terrain_dir is not None,
    )


if __name__ == "__main__":
    main()
