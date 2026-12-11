"""Score the frozen FreeSplatter-S CO3D pairs on MetaX C500."""

from evaluation.co3d_freesplatter.score import main
from tianyi.platforms.MUXI_C500.freesplatter_scene.infer import configure_convolution

if __name__ == "__main__":
    configure_convolution()
    main()
