"""Run Wan2.1 I2V 480p Q4_K_M on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_wan import image_to_video, rgb_image

if __name__ == "__main__":
    image_to_video("wan21_i2v_480p_q4_k_m", condition=rgb_image, quantized=True)
