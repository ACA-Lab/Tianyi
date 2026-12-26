"""Run the original SANA-Video CLI with the MLU precision and pinned Gemma cache."""

import os
import runpy
import sys
from pathlib import Path

from tianyi.models.sana_video_native import GEMMA_REPO, GEMMA_REVISION


def main():
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    cache = Path(sys.argv[2]).with_name("hub")
    repo = cache / ("models--" + GEMMA_REPO.replace("/", "--"))
    snapshots = repo / "snapshots"
    refs = repo / "refs"
    snapshots.mkdir(parents=True)
    refs.mkdir()
    (snapshots / GEMMA_REVISION).symlink_to(os.environ["SANA_GEMMA_PATH"])
    (refs / "main").write_text(GEMMA_REVISION)
    os.environ.update(
        HF_HOME=str(cache.parent),
        HF_HUB_CACHE=str(cache),
        HUGGINGFACE_HUB_CACHE=str(cache),
        TRANSFORMERS_CACHE=str(cache),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DIFFUSERS_OFFLINE="1",
    )

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
