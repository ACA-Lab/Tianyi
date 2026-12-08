"""Deblur RGB photographs with MAXIM on MetaX C500."""

import tensorflow as tf

from tianyi.models.maxim_s3_gopro import infer as reference
from tianyi.models.maxim_s3_gopro.infer import deblur as deblur
from tianyi.models.sr_cli import main


def load_model():
    tf.config.set_soft_device_placement(False)
    return reference.load_model()


if __name__ == "__main__":
    main(load_model, deblur, __doc__)
