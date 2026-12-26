"""Generate video with FastWan QAD 1.3B on MetaX C500."""

import os

from tianyi.models.fastwan_qad_1_3b.infer import main

if __name__ == "__main__":
    # FastVideo creates a relative output directory even when saving is disabled.
    os.chdir("/outputs")
    main()
