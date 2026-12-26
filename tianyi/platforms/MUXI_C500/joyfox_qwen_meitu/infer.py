"""Edit an image with joyfox's Qwen-Image-Edit-MeiTu on MetaX C500."""

from tianyi.models.joyfox_qwen_meitu.infer import main

if __name__ == "__main__":
    main(server_args=("--disable-dynamic-vram", "--database-url", "sqlite:///:memory:"))
