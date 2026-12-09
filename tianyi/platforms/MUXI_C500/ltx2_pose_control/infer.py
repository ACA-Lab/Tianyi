"""Generate an LTX-2 19B video from pose guides on MetaX C500."""

from tianyi.models.ltx2_pose_control.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--reserve-vram",
            "4",
            "--cpu-vae",
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--database-url",
            "sqlite:////dev/shm/ltx-pose-comfyui.db",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "image_batch.py",
        ),
    )
