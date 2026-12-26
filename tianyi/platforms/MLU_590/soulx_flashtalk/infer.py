"""Run the author FlashTalk pipeline on a single MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.soulx_flashtalk.infer import main

if __name__ == "__main__":
    main()
