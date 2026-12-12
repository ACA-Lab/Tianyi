"""Generate Tune-A-Video DF Bear Guitar clips on MetaX C500."""

from pathlib import Path

from tianyi.models.tuneavideo_df_bear_guitar import infer
from tianyi.models.tuneavideo_video import generate

if __name__ == "__main__":
    generate(Path(infer.__file__).with_name("config.json"))
