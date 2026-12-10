# LongAnimateDiff on MLU590

LongAnimateDiff adds a 32-frame motion adapter to Stable Diffusion 1.5. It renders 512 × 512 video at 8 fps on one MLU590 using FP16, 30 DDIM steps and guidance 7.5. The adapter and base weights come from pinned Hugging Face releases, and the Diffusers configuration comes from ModelScope. [A100 model and sources](../../../models/long_animatediff/README.md)

```sh
bash tianyi/platforms/MLU_590/long_animatediff/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/long_animatediff.mp4
```

The evaluator generates videos for 15 VBench T2V prompts and scores 16 dimensions with the shared VBench runtime. The archived MLU590 score was **0.716667**. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model long_animatediff
```
