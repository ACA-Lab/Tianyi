"""Extract VGG19 block5_pool embeddings on MetaX C500."""

import tensorflow as tf

from tianyi.models.image_features import run_cli
from tianyi.models.vgg19_block5.infer import encode as encode_saved_model


def encode(paths):
    (gpu,) = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    return encode_saved_model(paths)


if __name__ == "__main__":
    run_cli(encode, __doc__)
