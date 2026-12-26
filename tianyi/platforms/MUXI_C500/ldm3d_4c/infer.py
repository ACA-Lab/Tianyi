"""Generate RGB and single-channel depth with Intel LDM3D-4C on MetaX C500."""

from tianyi.models.ldm3d_4c.infer import generate, load_model, run_cli

if __name__ == "__main__":
    run_cli(__doc__, load_model, generate)
