from tianyi.models.scoresdeve_ema_shapes3d64.infer import load_pipeline
from tianyi.models.unconditional_ddpm import parse_args
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.score_sde import generate

if __name__ == "__main__":
    args = parse_args(seed=59500)
    use_fp32()
    pipe = load_pipeline(device="npu:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "batch_size": 4,
        "num_inference_steps": 1000,
        "component_layout": "subfolders",
    }
    generate(pipe, config, args)
