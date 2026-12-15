"""Generate a short LongLive-RAG video on MetaX C500."""

import os

from tianyi.models.longlive_rag.infer import main

if __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "0"
    main()
