"""Generate text-to-video clips with Wan2.2 VACE Fun on MetaX C500."""

import os

from tianyi.models.wan22_vace_fun_a14b.infer import main

if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "SDPA"
    main()
