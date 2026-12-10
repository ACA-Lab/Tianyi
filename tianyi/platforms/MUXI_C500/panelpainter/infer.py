"""Edit images with PanelPainter V3 on MetaX C500."""

from tianyi.models.panelpainter.infer import main

if __name__ == "__main__":
    main(server_args=["--reserve-vram", "20"])
