# Wan2.2 General I2V LoRA on MLU590

[Wan2.2 General I2V](https://huggingface.co/lopi999/Wan2.2-I2V_General-NSFW-LoRA/tree/aeef17d7fa51d753ab7d1004ddb4f218a95d756d) animates a reference image with two adapters. LightX2V merges one into each [Wan2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) expert at strength 1. The high-noise expert handles the first 15 steps and the low-noise expert handles the remaining 25.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. Inference downloads the weights pinned in [config.json](../../../models/wan22_general_i2v_lora/config.json) from Hugging Face.

Example input · [bear.jpg](../../../models/wan22_general_i2v_lora/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_general_i2v_lora/run.sh \
  --image /workspace/tianyi/models/wan22_general_i2v_lora/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The example generates 17 frames at 16 fps. LightX2V fits the image to the 480 × 832 pixel budget and keeps its aspect ratio.
## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md#mlu590) uses 15 images and seeds 42–56. Both platforms use the original benchmark prompts without adding the adapter trigger.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_general_i2v_lora
```

The mean across ten dimensions was **0.791723** on A100 and **0.793537** on MLU590.
