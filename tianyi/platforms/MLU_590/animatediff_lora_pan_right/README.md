# AnimateDiff Motion LoRA Pan Right on MLU590

Pan Right adds a rightward camera movement to text-to-video clips. It uses Realistic Vision V5.1, Motion Adapter v1.5.2 and the MSE VAE. One MLU590 renders 16 frames at 512 × 512 and 8 fps in FP16 with 25 DDIM steps, guidance 7.5 and LoRA strength 1. The shared image downloads the pinned Hugging Face weights on first use. [A100 model and weights](../../../models/animatediff_lora_pan_right/README.md)

```sh
bash tianyi/platforms/MLU_590/animatediff_lora_pan_right/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/pan_right.mp4
```

The evaluator generates videos for 15 VBench T2V prompts and scores 16 dimensions with the shared VBench CPU runtime. The archived MLU590 score was **0.379923**. [VBench T2V](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_lora_pan_right
```
