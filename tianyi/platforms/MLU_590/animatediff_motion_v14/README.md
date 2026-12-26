# AnimateDiff Motion Adapter v1.4 on MLU590

AnimateDiff v1.4 adds motion to Realistic Vision V5.1 with the EMA VAE. It uses the A100 settings with FP32, 25 DDIM steps and guidance 7.5. It generates eight 512 × 512 frames at 10 fps. The MP4 preserves the palette and timing of the original GIF. The shared image downloads the pinned Hugging Face weights on first use. [A100 model and weights](../../../models/animatediff_motion_v14/README.md)

```sh
bash tianyi/platforms/MLU_590/animatediff_motion_v14/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_v14.mp4
```

The evaluator generates videos for 15 VBench T2V prompts and scores 16 dimensions with the shared VBench CPU runtime. The archived MLU590 score was **0.645465**. [VBench T2V](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_motion_v14
```
