"""Animate a reference image with Remade Crash Zoom In."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_crash_zoom_in", __doc__)


if __name__ == "__main__":
    main()
