"""Generate class-conditioned PixNerd images on MetaX C500."""

import os

from tianyi.models.pixnerd_xl_p16.infer import main

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    main()
