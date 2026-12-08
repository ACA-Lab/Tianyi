# Wan2.1-Fun-V1.1-1.3B-Control on MLU590

Generate a 480 × 832 video from a prompt and the author's pose clip.
The model uses BF16, 50 Flow steps, guidance 6, shift 3 and the same
TeaCache settings as the A100 run. It renders 49 frames at 16 fps.
[Checkpoint](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control/tree/a116c52b08182f7a5916eae7a47fcd61a9467a04) · [Pose clip](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/pose.mp4)

```sh
bash tianyi/platforms/MLU_590/wan21_fun_v11_1_3b_control/run.sh \
  --prompt 'a person dancing' --seed 42 --output /outputs/pose.mp4
```

The evaluation pairs 15 prompts and seeds with the same pose clip and
reports ten VBench custom-input dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_v11_1_3b_control
```
