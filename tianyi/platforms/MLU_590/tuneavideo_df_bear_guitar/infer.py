"""Generate a three-frame Tune-A-Video DF Bear Guitar clip on MLU590."""

import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/tuneavideo_df_bear_guitar/config.json"
)

if __name__ == "__main__":
    # The original loader uses the slow CLIP tokenizer.
    for backend in ("xformers", "transformer_engine", "mistral_common", "tokenizers"):
        sys.modules[backend] = None

    from tianyi.models.tuneavideo_video import generate

    set_precision()
    generate(CONFIG, device="mlu:0")
