"""Score the first registered GSO object with the C500 Pixal3D runner."""

from evaluation.gso_pixal3d.evaluate import main
from tianyi.platforms.MUXI_C500.pixal3d.infer import configure

if __name__ == "__main__":
    configure()
    main()
