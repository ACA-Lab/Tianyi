"""Run Wan2.1 T2V 1.3B Q4_0 on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_wan import text_to_video

if __name__ == "__main__":
    text_to_video("wan21_t2v_1_3b_q4_0", npu_solver=True)
