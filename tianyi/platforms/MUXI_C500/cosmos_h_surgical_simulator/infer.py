"""Run Cosmos-H on a MetaX C500 with one Open-H action sequence per episode."""

import os

from tianyi.models.cosmos_h_surgical_simulator.infer import main

if __name__ == "__main__":
    os.environ.update(
        COSMOS_INTERNAL="1",
        WANDB_MODE="offline",
        WANDB_DIR="/outputs",
        NO_ALBUMENTATIONS_UPDATE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    main()
