"""Reconstruct a textured 3DTopia-XL mesh on MetaX C500."""

import os

from tianyi.models.threedtopia_xl.infer import main

if __name__ == "__main__":
    os.environ["XFORMERS_DISABLED"] = "1"
    main()
