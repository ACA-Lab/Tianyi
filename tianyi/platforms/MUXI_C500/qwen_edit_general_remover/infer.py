"""Edit an image with Qwen Edit General Remover on MetaX C500."""

from tianyi.platforms.MUXI_C500.qwen_edit import run

if __name__ == "__main__":
    run("qwen_edit_general_remover", __doc__)
