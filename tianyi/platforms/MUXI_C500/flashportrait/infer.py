"""Animate a reference portrait on two MetaX C500 GPUs."""

import os

from tianyi.models.flashportrait.infer import main

if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    main()
