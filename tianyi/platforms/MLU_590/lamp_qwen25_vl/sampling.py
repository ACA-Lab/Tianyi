"""Sample one token per step with the A100 Philox lane assigned to its vocabulary ID."""

import math
from ctypes import c_float


def uniform(seed, step, token):
    mask = 0xFFFFFFFF
    x, y, z, w = step, 0, token, 0
    key_x, key_y = seed & mask, seed >> 32
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask
    return c_float(c_float(x).value * 2**-32 + 2**-33).value


def select_token(seed, step, candidates):
    def score(item):
        token, probability = item
        u = uniform(seed, step, token)
        exponential = 2**-24 if u >= 1 - 2**-24 else c_float(-math.log(u)).value
        return c_float(probability / exponential).value, -token

    return max(candidates, key=score)[0]
