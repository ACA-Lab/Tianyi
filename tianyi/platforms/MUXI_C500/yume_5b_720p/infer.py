"""Run the Yume-5B sampler in eager mode on MetaX C500."""

import os

from tianyi.models.yume_5b_720p.infer import main

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    main()
