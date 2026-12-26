"""Animate a portrait with KDTalker on MetaX C500."""

import os

from tianyi.models.kdtalker.infer import main

if __name__ == "__main__":
    os.environ["TIANYI_KDTALKER_SOURCE"] = "/opt/tianyi/kdtalker/upstream"
    main()
