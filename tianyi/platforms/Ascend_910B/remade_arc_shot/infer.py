"""Generate a 49-frame camera move with Remade Arc Shot."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_arc_shot", __doc__)


if __name__ == "__main__":
    main()
