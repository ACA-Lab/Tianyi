"""Evaluate TRELLIS.2 O-Voxel geometry on MetaX C500."""

from evaluation.gso_ovoxel.score import main
from tianyi.platforms.MUXI_C500.trellis2_4b.infer import configure

if __name__ == "__main__":
    configure()
    main()
