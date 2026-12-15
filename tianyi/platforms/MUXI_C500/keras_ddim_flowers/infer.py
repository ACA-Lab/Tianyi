"""Generate 64 × 64 flowers with the Keras DDIM SavedModel on MetaX C500."""

import tensorflow as tf

from tianyi.models.keras_ddim_flowers.infer import main

if __name__ == "__main__":
    (gpu,) = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    main()
