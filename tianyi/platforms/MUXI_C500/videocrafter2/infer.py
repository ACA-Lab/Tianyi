"""Generate VideoCrafter2 clips on a MetaX C500."""

from runpy import run_path

import torchvision

from tianyi.models.videocrafter2.infer import main

if __name__ == "__main__":
    # MetaX torchvision 0.15 uses a string frame type that PyAV 17 rejects.
    writer = run_path(
        "/opt/tianyi/hummingbird/torchvision_video.py",
        run_name="torchvision.io.videocrafter_video",
    )
    torchvision.io.write_video = writer["write_video"]
    main()
