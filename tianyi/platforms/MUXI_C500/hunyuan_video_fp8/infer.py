"""Generate HunyuanVideo FP8 clips on two MetaX C500 cards."""

import os

import torch

from tianyi.models.hunyuan_video_fp8.infer import main

if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    main()
