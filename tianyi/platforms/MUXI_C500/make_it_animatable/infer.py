"""Predict Mixamo joints for a mesh on MetaX C500."""

import os

from tianyi.models.make_it_animatable.infer import main

if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    main()
