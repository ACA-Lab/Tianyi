# Wan2.1-Fun-V1.1-14B-Control on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-14B-Control) from Hugging Face and generates 49 frames at 576 × 832 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_fun_v11_14b_control/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21_fun_v11_14b_control/sample.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_fun_v11_14b_control
```
