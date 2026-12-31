"""Run the 50 frozen Multi-Illumination relighting requests and ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        ascend=True,
        judge_451={"qwen_multi_angle_lighting"},
        benchmark="mid_relighting",
    )
