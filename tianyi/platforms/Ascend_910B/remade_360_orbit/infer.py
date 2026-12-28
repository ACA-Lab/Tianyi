"""Generate a 33-frame orbit with Remade 360 Orbit."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_360_orbit", __doc__)


if __name__ == "__main__":
    main()
