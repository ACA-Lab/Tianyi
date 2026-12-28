"""Animate a reference image with Remade Dolly Effect."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_dolly_effect", __doc__)


if __name__ == "__main__":
    main()
