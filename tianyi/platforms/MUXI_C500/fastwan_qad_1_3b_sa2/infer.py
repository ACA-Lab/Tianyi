"""Generate FastWan QAD 1.3B SA2 videos on MetaX C500."""

import os

if __name__ == "__main__":
    # FastVideo selects the attention backend at import time.
    os.environ["FASTVIDEO_ATTENTION_BACKEND"] = "TORCH_SDPA"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.chdir("/outputs")

    from tianyi.models.fastwan_qad_1_3b_sa2.infer import main

    main()
