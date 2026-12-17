"""Animate a reference image with CogVideoX-Fun 5B InP on MLU590."""

from tianyi.platforms.MLU_590.cogvideox_fun import run

FREQUENCY_SHA256 = "45f76118a95820aae8c2470af111d0af1daa8cc6a3bd736ee6b67a80a561d997"

if __name__ == "__main__":
    run(
        "cogvideox_fun_5b_inp",
        __doc__,
        resident=True,
        frequency_sha256=FREQUENCY_SHA256,
    )
