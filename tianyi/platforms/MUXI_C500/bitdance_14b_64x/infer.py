"""Generate images with BitDance-14B-64x on MetaX C500."""

from pathlib import Path

from tianyi.models.bitdance import run
from tianyi.models.bitdance_14b_64x import infer

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"), __doc__)
