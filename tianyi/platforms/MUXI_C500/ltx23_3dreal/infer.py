"""Restyle a rendered video with LTX-2.3 3DREAL on MetaX C500."""

from tianyi.models.ltx23_3dreal.infer import main

if __name__ == "__main__":
    main(extra_server_args=("--disable-cuda-malloc",))
