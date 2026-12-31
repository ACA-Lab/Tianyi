from tianyi.models.qwen_edit_2511_lightning_4step.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.qwen_edit import run_sequential


def load(config, *, offload_device):
    return load_pipeline(config, device=offload_device)


if __name__ == "__main__":
    run_sequential("qwen_edit_2511_lightning_4step", edit, load=load, eager_rms=True)
