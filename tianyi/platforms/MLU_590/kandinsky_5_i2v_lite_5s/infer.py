"""Generate five-second Kandinsky 5.0 videos on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.kandinsky_5_i2v_lite_5s.infer import main

if __name__ == "__main__":
    main(device="mlu:0")
