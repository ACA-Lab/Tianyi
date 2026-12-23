"""Compare the four sampled frame pairs using the A100 X-Dance scorer."""

import hashlib
from argparse import Namespace
from pathlib import Path

from evaluation.xdance_pose.evaluate import score
from tianyi.models.wan22_animate.infer import animate

# Hash decoded frames so container metadata does not affect the comparison.
FRAMES = {
    "sample.mp4": "42ad987a440a830e4350b70439e82c1d25cdbb0fbbbb1bd5f34509442151753b",
    "src_face.mp4": "ce5465c2e0f43f93307382e03341e399e4d8183e315da94dc142443526dc704f",
    "src_pose.mp4": "1f244274b7411b831f87e48e158c438b6257e1b2d4de3cae4186ec23fcd9e604",
    "src_ref.png": "f714420d80512b234ba7824c303e251d1c76943fa44d7d07b5a1e2c512d76fdf",
}


def check_inputs(directory):
    import cv2

    for name, expected in FRAMES.items():
        capture = cv2.VideoCapture(str(directory / name))
        digest = hashlib.sha256()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                digest.update(frame)
        finally:
            capture.release()
        if digest.hexdigest() != expected:
            raise ValueError(f"Prepare {name} on the A100 with prepare_MLU590.py")


if __name__ == "__main__":
    output = Path("/outputs")
    check_inputs(output)
    args = Namespace(
        output=output / "generated.mp4",
        prompt="视频中的人在做动作",
        seed=50,
        frames=77,
    )
    animate(args, fixture=output)
    score(output)
