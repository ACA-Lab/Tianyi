"""Run Wan2.1 FLF2V 720p Q3_K_S on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_wan import image_to_video, rgb_image

if __name__ == "__main__":
    image_to_video("wan21_flf2v_q3_k_s", condition=rgb_image, quantized=True)
