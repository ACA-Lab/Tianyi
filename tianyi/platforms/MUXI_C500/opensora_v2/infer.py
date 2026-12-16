"""Run the Open-Sora v2 image and video stages on a single MetaX C500."""

import os

from tianyi.models.opensora_v2.infer import main

if __name__ == "__main__":
    os.environ["DISABLE_SAGEATTENTION"] = "1"
    main()
