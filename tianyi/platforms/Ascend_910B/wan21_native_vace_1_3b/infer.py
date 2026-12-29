"""Generate Wan2.1 VACE clips from a reference image on Ascend 910B."""

from tianyi.models.wan21_native_vace_1_3b.infer import main

if __name__ == "__main__":
    main("/opt/tianyi/wan21-vace/generate.py")
