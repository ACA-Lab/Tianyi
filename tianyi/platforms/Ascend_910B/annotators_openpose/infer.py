"""Detect BODY_18 keypoints at the input resolution on Ascend 910B."""

import cv2

from tianyi.models.annotators_openpose.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    cv2.setNumThreads(2)
    main()
