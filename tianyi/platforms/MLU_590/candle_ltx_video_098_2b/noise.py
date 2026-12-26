"""Draw the VAE noise on the host with the same cuRAND API as Candle."""

import ctypes as ct
from pathlib import Path

LIB = Path("/opt/tianyi/candle-video/nvidia")
CURAND_RNG_PSEUDO_DEFAULT = 100


def check(status):
    if status:
        raise RuntimeError(f"cuRAND returned status {status}")


def write_noise(directory, seed):
    # The VAE downsamples 97 frames at 512 × 768 by 8 in time and 32 in space.
    count = 128 * 13 * 16 * 24
    noise = (ct.c_float * count)()
    ct.CDLL(str(LIB / "cuda_runtime/lib/libcudart.so.12"))
    rng = ct.CDLL(str(LIB / "curand/lib/libcurand.so.10"))
    generator = ct.c_void_p()
    check(rng.curandCreateGeneratorHost(ct.byref(generator), CURAND_RNG_PSEUDO_DEFAULT))
    try:
        check(rng.curandSetPseudoRandomGeneratorSeed(generator, ct.c_uint64(seed)))
        check(
            rng.curandGenerateNormal(
                generator, noise, ct.c_size_t(count), ct.c_float(0), ct.c_float(1)
            )
        )
    finally:
        check(rng.curandDestroyGenerator(generator))
    path = directory / f"seed_{seed}.f32le"
    path.write_bytes(bytes(noise))
    return path
