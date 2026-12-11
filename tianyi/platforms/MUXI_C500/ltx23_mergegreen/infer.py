"""Fill the middle of a video with MergeGreen on MetaX C500."""

from tianyi.models.ltx23_mergegreen.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--fp32-vae",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "image_batch.py",
        )
    )
