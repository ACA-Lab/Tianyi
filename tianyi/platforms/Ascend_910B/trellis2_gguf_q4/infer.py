"""Reconstruct a textured mesh with the CANN backend of trellis.cpp."""

import os

from tianyi.models.trellis2_gguf_q4 import infer


def reconstruct(image, output, seed):
    libraries = "/opt/tianyi/trellis-cpp:" + os.environ["LD_LIBRARY_PATH"]
    infer.reconstruct(
        image,
        output,
        seed,
        backend_args=(
            "--backend",
            "CANN0",
            "--sched",
            "on",
            "--threads",
            "4",
            "--no-fa",
        ),
        env={**os.environ, "LD_LIBRARY_PATH": libraries, "GGML_NO_BACKTRACE": "1"},
    )


if __name__ == "__main__":
    infer.main(reconstruct)
