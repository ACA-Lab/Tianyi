"""Synchronize speech with the chunyu-li LatentSync checkpoint on MetaX C500."""

from tianyi.models.latentsync_chunyu.infer import MODEL
from tianyi.platforms.MUXI_C500.latentsync.infer import main

if __name__ == "__main__":
    main(MODEL)
