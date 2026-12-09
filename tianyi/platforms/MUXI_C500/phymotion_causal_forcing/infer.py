"""Run PhyMotion Causal Forcing with the MetaX C500 runtime."""

import os

from tianyi.models.phymotion_causal_forcing.infer import main

if __name__ == "__main__":
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/hf/torchinductor")
    os.environ.setdefault("TRITON_CACHE_DIR", "/hf/triton")
    main()
