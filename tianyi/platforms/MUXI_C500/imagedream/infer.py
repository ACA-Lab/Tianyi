"""Generate four ImageDream views on MetaX C500."""

import os

from tianyi.models.imagedream.infer import main

if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    main()
