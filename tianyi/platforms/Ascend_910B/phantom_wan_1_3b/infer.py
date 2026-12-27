"""Generate a subject-conditioned video with Phantom-Wan 1.3B on Ascend 910B."""

from tianyi.models.phantom_wan_1_3b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main()
