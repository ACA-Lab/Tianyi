"""Generate CogVideoX 1.5 SAT videos with the MACA PyTorch backend."""

import os

from tianyi.models.cogvideox15_5b_sat.infer import main

if __name__ == "__main__":
    os.environ["DS_ACCELERATOR"] = "cuda"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    main()
