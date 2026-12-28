"""Animate a reference image with Remade Crush."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_crush", __doc__)


if __name__ == "__main__":
    main()
