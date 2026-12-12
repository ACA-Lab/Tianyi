"""Upscale an image 4× with Jasper FLUX.1-dev ControlNet on MetaX C500."""

from tianyi.models.jasper_flux_upscaler.infer import load_model, main, upscale

__all__ = ["load_model", "upscale"]


if __name__ == "__main__":
    main()
