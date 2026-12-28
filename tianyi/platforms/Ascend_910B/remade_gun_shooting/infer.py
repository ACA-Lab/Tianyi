"""Animate a reference image with Remade Gun-Shooting."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_gun_shooting", __doc__)


if __name__ == "__main__":
    main()
