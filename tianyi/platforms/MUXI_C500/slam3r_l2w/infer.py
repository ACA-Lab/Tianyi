"""Register SLAM3R point maps with Local-to-World on MetaX C500."""

from tianyi.models.slam3r_i2p.infer import run
from tianyi.models.slam3r_l2w.infer import infer_scene

if __name__ == "__main__":
    run(infer_scene, __doc__)
