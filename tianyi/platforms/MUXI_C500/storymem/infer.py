"""Run StoryMem's single-shot memory workflow on MetaX C500."""

import os

from tianyi.models.storymem.infer import main

if __name__ == "__main__":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    main()
