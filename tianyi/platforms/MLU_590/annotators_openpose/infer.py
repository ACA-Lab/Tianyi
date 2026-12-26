"""Detect BODY_18 keypoints on MLU590."""

from annotator.openpose.body import Body
from huggingface_hub import hf_hub_download

from tianyi.models.annotators_openpose.infer import REPO, REVISION, main
from tianyi.platforms.MLU_590.precision import set_precision


def load_detector():
    set_precision()
    checkpoint = hf_hub_download(REPO, "body_pose_model.pth", revision=REVISION)
    return Body(checkpoint, device="mlu:0")


if __name__ == "__main__":
    main(load=load_detector)
