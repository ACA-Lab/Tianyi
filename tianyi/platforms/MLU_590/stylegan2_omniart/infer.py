"""Run the serialized OmniArt StyleGAN2 generator on MLU590."""

import hashlib

from torch_utils import persistence

from tianyi.models.stylegan2_omniart.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

SOURCE_SHA256 = "b6f14e8fa2a95de4d38218fef31380c6a70de770f585107e209ff83075c307ef"


def allow_mlu_fp16(meta):
    if meta.class_name == "SynthesisBlock":
        source = meta.module_src
        if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256:
            raise ValueError("Unexpected OmniArt StyleGAN2 synthesis source")
        # Keep the four high-resolution blocks on the mixed precision path.
        meta.module_src = source.replace(
            "if ws.device.type != 'cuda':",
            "if ws.device.type not in ('cuda', 'mlu'):",
            1,
        )
    return meta


if __name__ == "__main__":
    set_precision()
    persistence.import_hook(allow_mlu_fp16)
    main("mlu:0")
