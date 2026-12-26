"""Generate molecular graphs from the published SavedModel on MetaX C500."""

import tensorflow as tf

from tianyi.models.wgan_molecular_graphs import infer as reference


def generate(latents, batch_size):
    tf.config.experimental.enable_tensor_float_32_execution(False)
    (gpu,) = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    return reference.generate(latents, batch_size)


if __name__ == "__main__":
    reference.main(generate)
