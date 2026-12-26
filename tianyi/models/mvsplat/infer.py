"""Render novel views from posed context images using the MVSplat DTU preset."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/mvsplat")
AUTHOR_INDEX = SOURCE / "assets/evaluation_index_dtu_nctx2.json"


def render(dataset, output, index=None, module="src.main"):
    index = index or AUTHOR_INDEX
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    output = output.resolve()
    subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "+experiment=dtu",
            "mode=test",
            "dataset/view_sampler=evaluation",
            f"dataset.view_sampler.index_path={index.resolve()}",
            f"dataset.roots=[{dataset.resolve()}]",
            "dataset.test_times_per_scene=1",
            "data_loader.test.batch_size=1",
            "data_loader.test.num_workers=0",
            f"checkpointing.load={checkpoint}",
            "test.compute_scores=false",
            "test.save_image=true",
            f"test.output_path={output}",
            f"output_dir={output}",
            f"hydra.run.dir={output / 'run'}",
        ],
        cwd=SOURCE,
        check=True,
    )
    return output / "dtu/views2"


def main(renderer=render):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=AUTHOR_INDEX)
    args = parser.parse_args()
    renderer(args.dataset, args.output_dir, args.index)


if __name__ == "__main__":
    main()
