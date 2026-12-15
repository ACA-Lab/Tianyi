"""Run Phantom Wan 14B FusionX Q6_K on MLU590."""

from tianyi.models.phantom_wan14b_fusionx_q6_k_fp32_conv.infer import main
from tianyi.platforms.MLU_590.wan_quantstack import prepare_server

if __name__ == "__main__":
    main("tianyi.platforms.MLU_590.wan_quantstack", prepare_server)
