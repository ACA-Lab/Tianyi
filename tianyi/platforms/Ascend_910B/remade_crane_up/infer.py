"""Animate a reference image with Remade Crane Up."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_crane_up", __doc__)


if __name__ == "__main__":
    main()
