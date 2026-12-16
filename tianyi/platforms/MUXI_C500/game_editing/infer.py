"""Relight a game scene from five G-buffer videos on MetaX C500."""

import os

from tianyi.models.game_editing.infer import main

if __name__ == "__main__":
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    main()
