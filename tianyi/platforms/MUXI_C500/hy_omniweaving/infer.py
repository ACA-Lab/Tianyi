"""Animate a reference image with HY-OmniWeaving on MetaX C500."""

import os

from tianyi.models.hy_omniweaving.infer import main

if __name__ == "__main__":
    # The author initializes a device mesh even for one worker.
    os.environ.update(
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29510",
    )
    main()
