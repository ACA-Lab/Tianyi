"""Animate a reference image with Remade Jungle."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_jungle", __doc__)


if __name__ == "__main__":
    main()
