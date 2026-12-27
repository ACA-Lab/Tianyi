import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import philox_words


def sample_token(probabilities, seed, step):
    columns = torch.where(probabilities > 0)[0]
    # Each token consumes one Philox block per vocabulary entry on A100.
    raw = philox_words(seed, columns.numpy(), step)[0]
    uniform = (raw.astype(np.float32) + 0.5) * np.float32(2**-32)
    eps = np.finfo(np.float32).eps / 2
    noise = np.where(uniform >= 1 - eps, eps, -np.log(uniform))
    index = (probabilities[columns] / torch.from_numpy(noise)).argmax()
    return int(columns[index])
