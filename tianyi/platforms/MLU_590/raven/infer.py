"""Launch RAVEN with the same packed SDPA path as the validated MLU run."""

import os

from tianyi.models.raven.infer import main

if __name__ == "__main__":
    os.environ["FLASH_ATTN_2_AVAILABLE"] = "0"
    os.environ["FLASH_ATTN_3_AVAILABLE"] = "0"
    main()
