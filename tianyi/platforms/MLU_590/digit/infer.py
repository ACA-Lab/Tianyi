"""Generate DiGIT images on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.digit.infer import main

if __name__ == "__main__":
    main(device_type="mlu")
