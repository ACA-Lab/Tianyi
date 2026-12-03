"""Select the CIFAR-10 test images used by the GPU Inception evaluation."""

import numpy as np
from PIL import Image

from evaluation.clean_fid._reference import cifar_test_batch
from evaluation.clean_fid.feature_audit import score_references


def write_reference(directory, protocol):
    class_index = protocol.get("class_index")
    batch = cifar_test_batch()
    for index, (flat, label) in enumerate(zip(batch[b"data"], batch[b"labels"])):
        if class_index is not None and label != class_index:
            continue
        rgb = np.asarray(flat, dtype=np.uint8).reshape(3, 32, 32).transpose(1, 2, 0)
        Image.fromarray(rgb).save(directory / f"{index:05d}.png")


if __name__ == "__main__":
    score_references(write_reference)
