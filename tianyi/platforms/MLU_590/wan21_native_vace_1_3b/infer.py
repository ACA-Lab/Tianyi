"""Run the Wan2.1 VACE 1.3B author implementation on MLU590."""

from tianyi.models.wan21_native_vace_1_3b.infer import main

if __name__ == "__main__":
    main("/opt/tianyi/wan21/generate.py")
