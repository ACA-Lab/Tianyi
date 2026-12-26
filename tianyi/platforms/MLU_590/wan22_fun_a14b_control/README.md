# Wan2.2-Fun A14B Control on MLU590

The model animates a reference image using the [pose clip](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/pose.mp4) bundled with VideoX-Fun. Both BF16 experts stay on one MLU590. The sampler uses 50 flow-matching steps, guidance 6 and shift 5.

## Inference

Run from the repository root. The first run downloads the [weights](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control) from Hugging Face.

Example input · [bear.jpg](../../../models/wan22_fun_a14b_control/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_fun_a14b_control/run.sh \
  --image /workspace/tianyi/models/wan22_fun_a14b_control/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/wan22_fun_a14b_control.mp4
```

The output contains 81 frames at 480 × 832 and 16 fps.

## VBench

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_fun_a14b_control
```

The evaluator downloads the 15 VBench reference images and uses the same pose sequence for each prompt. It averages ten image-to-video dimensions. Seeds run from 42 to 56. Results are saved under `outputs/wan22_fun_a14b_control/`.
