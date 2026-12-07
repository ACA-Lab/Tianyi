"""Generate RGB and 16-bit depth with Intel LDM3D on MetaX C500."""

from tianyi.models.ldm3d.infer import generate, load_model, run_cli

if __name__ == "__main__":
    run_cli(__doc__, load_model, generate)
