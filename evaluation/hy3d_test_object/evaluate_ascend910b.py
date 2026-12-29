"""Evaluate 3D reconstruction on HY3D-Bench with Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "hy3d_test_object",
        (
            "direct3d_s2",
            "hunyuan3d_2mini_turbo",
            "hunyuan3d_2mv",
            "hy3d_bench_2048",
            "manifold",
            "michelangelo",
            "partcrafter",
            "trellis_image_large",
            "trellis_normal",
            "triposg",
        ),
        "hy3d",
        python_paths={
            "direct3d_s2": "/opt/tianyi/direct3d-s2:/opt/tianyi/mapanything/dinov2:/opt/tianyi/imm:/opt/tianyi/triposg:/opt/sd1:/opt/sd15",
            "hunyuan3d_2mini_turbo": "/opt/tianyi/hunyuan3d2:/opt/sd1",
            "hunyuan3d_2mv": "/opt/tianyi/hunyuan3d2:/opt/sd1",
            "hy3d_bench_2048": "/opt/tianyi/ultrashape:/opt/sd1:/opt/tianyi/lightningdit",
            "manifold": "/opt/tianyi/trellis-text:/opt/wan",
            "michelangelo": "/opt/tianyi/michelangelo:/opt/lightning19",
            "partcrafter": "/opt/tianyi/partcrafter:/opt/sd1:/opt/sd15:/opt/tianyi/imm:/opt/peft017",
            "trellis_image_large": "/opt/tianyi/trellis-text:/opt/wan",
            "trellis_normal": "/opt/tianyi/trellis-text:/opt/wan",
            "triposg": "/opt/tianyi/triposg:/opt/tianyi/triposg/scripts:/opt/sd1:/opt/sd15:/opt/tianyi/imm:/opt/peft017",
        },
    )
