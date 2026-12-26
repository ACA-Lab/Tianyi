"""Transfer lighting and tone from a reference photograph on MetaX C500."""

from tianyi.models.qwen_light_migration.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--database-url",
            "sqlite:///:memory:",
        ),
        copy_input=True,
        # Retire the loaded graph between pairs to avoid accumulating VRAM allocations.
        restart_server=True,
    )
