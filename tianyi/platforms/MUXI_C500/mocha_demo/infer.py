"""Generate a speaking video with MoCha Demo on MetaX C500."""

import os

from tianyi.models.mocha_demo.infer import main

if __name__ == "__main__":
    os.environ["PATH"] = "/opt/tianyi/ffmpeg44/bin:" + os.environ["PATH"]
    main()
