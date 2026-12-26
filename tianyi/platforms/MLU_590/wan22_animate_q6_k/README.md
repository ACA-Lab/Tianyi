# Wan2.2 Animate Q6_K on MLU590

Wan2.2 Animate generates a short video from a reference image and a text
prompt. The [A100 workflow](../../../models/wan22_animate_q6_k/workflow.json)
runs 30 Euler steps with the simple schedule, CFG 1 and shift 8. It trims
the reference latent before decoding and saves a 33-frame MP4 at 480 × 832
and 16 fps.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository
root. The first run downloads the [Q6_K checkpoint](https://huggingface.co/QuantStack/Wan2.2-Animate-14B-GGUF/tree/33c51bb84d4e70ffc0d088aeb6068d40d9446fa3), FP8 UMT5
text encoder and Wan VAE from Hugging Face.

Example input · [bear.jpg](../../../models/wan22_animate_q6_k/bear.jpg)

```bash
tianyi/platforms/MLU_590/wan22_animate_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_animate_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22_animate_q6_k.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15
image and prompt pairs as A100, with seeds 42–56. The mean over 10 dimensions
was **0.750351** on MLU590 and **0.747349** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_animate_q6_k
```
