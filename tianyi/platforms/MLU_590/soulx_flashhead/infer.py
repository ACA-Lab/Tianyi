"""Animate a portrait from speech with SoulX-FlashHead Lite on MLU590."""

import sys

from tianyi.models.soulx_flashhead.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.setdefault("transformer_engine", None)
    set_precision()
    main()
