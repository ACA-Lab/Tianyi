"""Measure nominal-view PSNR and global SSIM on the GSO objects."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "gso_zero123-ascend910b",
        "/opt/tianyi/zero123",
        "-c",
        "from evaluation.gso_zero123.evaluate import main; "
        "main('tianyi.platforms.Ascend_910B', ('zero123',))",
    )
