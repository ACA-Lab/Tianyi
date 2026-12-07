"""Run the VideoCoF fast pipeline in the MetaX C500 image."""

import os

from tianyi.models.videocof.infer import main

if __name__ == "__main__":
    os.environ["VIDEOCOF_SOURCE"] = "/opt/tianyi/videocof"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "8"
    main()
