"""Run both Wan-Dancer stages on a pair of C500 cards."""

import os

from tianyi.models.wan_dancer.infer import main

if __name__ == "__main__":
    os.environ.update(
        DISABLE_SAGEATTENTION="1",
        OPENBLAS_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        NUMBA_CACHE_DIR="/tmp/numba",
    )
    main()
