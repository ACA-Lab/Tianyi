# Wan2.1-Fun-V1.1-1.3B-Control

Generate a 480 × 832 video from a prompt and the author’s bundled pose clip. The archived run produced 49 frames at 16 fps with BF16, 50 Flow steps, guidance 6, shift 3, sequential CPU offload and TeaCache threshold 0.1 after five warm-up steps. Each worker used one A100. [Checkpoint](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control/tree/a116c52b08182f7a5916eae7a47fcd61a9467a04) · [Author’s pose video](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/pose.mp4) · [Inference parameters](config.json)

```sh
bash tianyi/models/wan21_fun_v11_1_3b_control/run.sh --prompt 'a person dancing' --seed 42 --output /outputs/wan21_fun_v11_1_3b_control/sample.mp4
```

The supplementary evaluation pairs 15 frozen prompts and seeds 42–56 with the same pose clip. All 15 archived videos decoded for all 49 frames. VBench 0.1.5 scored ten dimensions in custom-input mode. Each dimension averages its 15 per-video scores. The imaging-quality entries are divided by 100 before aggregation. The recorded macro mean was **0.5856367611**. This score measures visual quality and text alignment across prompts with a fixed pose. Pose fidelity is outside its scope. [Prompt set](../../../evaluation/vbench_t2v/fixtures.json) · [Scoring code](../../../evaluation/vbench_t2v/_custom_score.py)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_v11_1_3b_control
```
