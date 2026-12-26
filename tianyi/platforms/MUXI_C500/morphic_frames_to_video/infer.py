"""Interpolate video between two endpoint images on four MetaX C500 GPUs."""

import os

from tianyi.models.morphic_frames_to_video.infer import main

if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    os.environ["MACA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[
        rank
    ]
    main()
