# Phantom Wan 14B FusionX Q6_K on MLU590

[Phantom Wan](https://huggingface.co/QuantStack/Phantom_Wan_14B_FusionX-GGUF) animates a subject from a reference image and a prompt. The [workflow](../../../models/phantom_wan14b_fusionx_q6_k/workflow.json) uses the same image for both subject slots and produces 25 frames at 832 × 480 and 24 fps.

## Inference

The first run downloads the Q6_K checkpoint, UMT5 encoder and Wan VAE from the [pinned repositories](../../../models/phantom_wan14b_fusionx_q6_k/config.json). TF32 is disabled for matrix multiplication and convolution. UniPC solves its small FP32 coefficient systems on the CPU.

Example input · [bear.jpg](../../../models/phantom_wan14b_fusionx_q6_k/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/phantom_wan14b_fusionx_q6_k_fp32_conv/run.sh \
  --image /workspace/tianyi/models/phantom_wan14b_fusionx_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/phantom.mp4
```

## Evaluation

VBench I2V uses 15 reference images with seeds 42–56. Each clip uses eight UniPC steps, the simple scheduler, CFG 1 and shift 5. The score averages ten dimensions.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model phantom_wan14b_fusionx_q6_k_fp32_conv
```
