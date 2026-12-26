"""Animate a reference image with Remade Car Chase on MetaX C500."""

from tianyi.models.remade_car_chase.infer import main

if __name__ == "__main__":
    main(
        server_args=[
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        ]
    )
