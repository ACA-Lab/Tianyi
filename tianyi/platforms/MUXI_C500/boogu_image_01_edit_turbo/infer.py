"""Edit an image with Boogu Image 0.1 Edit Turbo on MetaX C500."""

from runpy import run_module

from tianyi.platforms.MUXI_C500.boogu_image_01_edit.infer import configure_boogu

if __name__ == "__main__":
    configure_boogu()
    run_module("tianyi.models.boogu_image_01_edit_turbo.infer", run_name="__main__")
