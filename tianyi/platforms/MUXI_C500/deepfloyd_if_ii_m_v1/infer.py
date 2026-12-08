"""Upscale an image with DeepFloyd IF-II-M v1.0 on MetaX C500."""

from tianyi.models.deepfloyd_if_ii_m_v1.infer import load_model
from tianyi.models.deepfloyd_if_sr import main

if __name__ == "__main__":
    main(load_model)
