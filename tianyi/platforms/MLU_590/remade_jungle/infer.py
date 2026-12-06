"""Animate a reference image with Remade Jungle on MLU590."""

from tianyi.platforms.MLU_590.comfy_wan_camera import run

if __name__ == "__main__":
    run(
        "remade_jungle",
        __doc__,
        server_args=(
            "--disable-dynamic-vram",
            "--disable-async-offload",
            "--disable-smart-memory",
            "--reserve-vram",
            "6",
        ),
    )
