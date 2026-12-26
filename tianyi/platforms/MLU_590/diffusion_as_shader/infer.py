"""Use the image-to-video pipeline with the MLU backend."""

import torch_mlu  # noqa: F401

from tianyi.models.diffusion_as_shader.infer import main

if __name__ == "__main__":
    main()
