# AnimateDiff Motion LoRA v1.5.3 on MLU590

This motion LoRA animates text prompts using Realistic Vision V5.1, Motion Adapter v1.5.3 and the MSE VAE. The adapter keeps the A100 settings with FP32 sampling, 25 DDIM steps, guidance 7.5 and LoRA strength 1. One MLU590 holds the model and renders 16 frames at 512 × 512 and 6.25 fps. The shared image downloads the pinned Hugging Face weights on first use. [A100 model and weights](../../../models/animatediff_lora_v1_5_3/README.md)

```sh
bash tianyi/platforms/MLU_590/animatediff_lora_v1_5_3/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff.mp4
```

The evaluator generates videos for 15 VBench T2V prompts and scores 16 dimensions with the shared VBench CPU runtime. The archived MLU590 score was **0.699306**. [VBench T2V](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_lora_v1_5_3
```
