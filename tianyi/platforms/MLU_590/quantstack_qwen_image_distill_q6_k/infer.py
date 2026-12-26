"""Generate images with QuantStack Qwen-Image-Distill Q6_K on MLU590."""

from tianyi.platforms.MLU_590.comfy_quantstack import run

if __name__ == "__main__":
    run("quantstack_qwen_image_distill_q6_k", __doc__, seed_node="8", save_node="10")
