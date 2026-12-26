"""Generate a Matrix-Game 3.0 clip on MetaX C500."""

import os

from tianyi.models.matrix_game_3.infer import main

if __name__ == "__main__":
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    main(rendezvous=("--master_addr", "127.0.0.1", "--master_port", "29679"))
