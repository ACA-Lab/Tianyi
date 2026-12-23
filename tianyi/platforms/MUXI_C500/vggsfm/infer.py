"""Reconstruct a scene with VGGSfM on one MetaX C500."""

import os

if __name__ == "__main__":
    os.environ["XFORMERS_DISABLED"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "8"
    from tianyi.models.vggsfm.infer import main

    main()
