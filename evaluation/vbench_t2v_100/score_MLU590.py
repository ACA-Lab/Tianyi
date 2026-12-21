"""Score the final Zeroscope clips with the seven VBench judges on MLU590."""

import packaging
import packaging.version
import pkg_resources
import torch_mlu  # noqa: F401

from .score import main

if __name__ == "__main__":
    pkg_resources.packaging = packaging
    main("mlu:0")
