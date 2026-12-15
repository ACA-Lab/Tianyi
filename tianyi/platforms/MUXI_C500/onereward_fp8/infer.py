"""Fill a source image with OneReward FP8 on MetaX C500."""

from pathlib import Path

from tianyi.models.onereward_fp8 import infer
from tianyi.platforms.MUXI_C500.onereward.infer import run

if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"), __doc__)
