"""Sample LightningDiT XL/1 in eager mode on MetaX C500."""

import os

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    from tianyi.models.lightningdit_xl_64ep.infer import main

    main()
