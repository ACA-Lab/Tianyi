# AnimateDiff-Lightning 8-Step on MLU590

AnimateDiff-Lightning adds a motion adapter to Stable Diffusion v1.5. The FP16 pipeline stays on one MLU590 and generates 16 frames at 512 × 512 and 8 fps. It uses eight Euler steps with trailing timestep spacing and guidance 1. The launcher downloads the pinned base and the [ByteDance motion adapter](https://huggingface.co/ByteDance/AnimateDiff-Lightning/tree/027c893eec01df7330f5d4b733bc9485ee02e8b2).

```sh
bash tianyi/platforms/MLU_590/animatediff_lightning_8step/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_lightning.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_lightning_8step
```

Evaluation generates videos for the 15 frozen prompts and scores 16 dimensions with the shared VBench CPU runtime. See the [evaluation protocol](../../../../evaluation/vbench_t2v/README.md).
