"""Run Wan2.1 T2V 14B Q3_K_M on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_wan import text_to_video

if __name__ == "__main__":
    text_to_video("wan21_t2v_14b_q3_k_m")
