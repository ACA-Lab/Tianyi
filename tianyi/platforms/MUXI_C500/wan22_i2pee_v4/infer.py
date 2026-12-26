"""Run the Wan 2.2 I2Pee V4 workflow on MetaX C500."""

from tianyi.models.wan22_i2pee_v4.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "wan22_native_shards",
        )
    )
