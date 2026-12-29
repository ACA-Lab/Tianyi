"""Animate a reference image with Remade Robot Face Reveal."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_robot_face_reveal", __doc__)


if __name__ == "__main__":
    main()
