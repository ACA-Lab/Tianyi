# Wan2.1-Fun-1.3B-Control on MLU590

[Wan2.1-Fun-1.3B-Control](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control)
accepts visual controls. This example uses only text and leaves the control
video, camera motion and reference image empty.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md).
For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100
and share `$HF_HOME/tianyi/a100-sincos` with the MLU. This reproduces the
A100 initial noise. The first run fetches the checkpoint from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/wan21_fun_1_3b_control/run.sh \
    --prompt 'a car driving down a road' --seed 42 --output /outputs/car.mp4
```

The MLU runs 20 BF16 steps with TeaCache and guidance 6. Layers move from
host memory to the card as needed. VideoX-Fun saves 17 frames at 320 × 576
and 8 fps using the [A100 settings](../../../models/wan21_fun_1_3b_control/config.json).

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_1_3b_control
```

The MLU generates 15 videos with seeds 42–56. The [VBench scorer](../../../../evaluation/vbench_t2v/README.md)
runs on CPU in the same image and averages 16 dimension scores.
