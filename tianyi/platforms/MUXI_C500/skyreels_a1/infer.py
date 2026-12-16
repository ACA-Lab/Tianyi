"""Transfer facial motion to a portrait with SkyReels-A1 on MetaX C500."""

import os

from tianyi.models.skyreels_a1.infer import main

if __name__ == "__main__":
    os.environ.update(
        PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="3",
    )
    main()
