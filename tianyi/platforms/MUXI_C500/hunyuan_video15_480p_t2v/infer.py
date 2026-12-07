"""Generate HunyuanVideo 1.5 480p text-to-video clips on MetaX C500."""

import os

from tianyi.models.hunyuan_video15_480p_t2v.infer import main

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "8"
    main()
