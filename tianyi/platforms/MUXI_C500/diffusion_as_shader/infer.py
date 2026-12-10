"""Generate videos with Diffusion-As-Shader on MetaX C500."""

import os

from tianyi.models.diffusion_as_shader.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    main()
