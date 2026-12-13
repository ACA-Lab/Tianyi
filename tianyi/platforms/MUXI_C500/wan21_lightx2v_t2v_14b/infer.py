"""Run Wan2.1 T2V 14B with LightX2V on MetaX C500."""

import os


def main():
    os.environ["PLATFORM"] = "metax_cuda"

    from lightx2v.models.networks.wan.infer import transformer_infer

    from tianyi.models.wan21_lightx2v_t2v_14b.infer import main as generate

    # MACA lacks the Triton scale-and-shift kernel used by Wan2.1.
    def modulate(x, scale, shift):
        return transformer_infer.modulate(x, scale, shift).to(x.dtype)

    transformer_infer.fuse_scale_shift_kernel = modulate
    generate()


if __name__ == "__main__":
    main()
