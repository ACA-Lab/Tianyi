"""Predict SLAM3R point maps on MetaX C500."""

from tianyi.models.slam3r_i2p.infer import infer_scene, run

if __name__ == "__main__":
    run(infer_scene, __doc__)
