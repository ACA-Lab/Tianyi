"""Edit a portrait's expression with PixelSmile on MLU590."""

import sys

if __name__ == "__main__":
    for optional in ("transformer_engine", "xformers"):
        sys.modules[optional] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.pixelsmile.infer import main

    main(device="mlu:0")
