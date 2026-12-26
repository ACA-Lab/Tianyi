"""Run the four-step Wan2.1 distillation CLI on MLU590."""

from tianyi.models.lightx2v_wan21_cfg_distill.infer import main

if __name__ == "__main__":
    main(module=f"{__package__}.generate")
