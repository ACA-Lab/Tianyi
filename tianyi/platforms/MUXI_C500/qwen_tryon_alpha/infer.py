"""Run FoxBaze Qwen Edit virtual try-on on MetaX C500."""

from tianyi.models.qwen_tryon_alpha.infer import main

if __name__ == "__main__":
    main(server_args=["--lowvram", "--reserve-vram", "12", "--async-offload", "1"])
