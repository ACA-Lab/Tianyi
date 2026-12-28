"""Edit an image with NVIDIA ChronoEdit on Ascend 910B."""

from pathlib import Path

from tianyi.models.chronoedit_14b import infer
from tianyi.platforms.Ascend_910B.chronoedit import run

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"), (768, 512), __doc__)
