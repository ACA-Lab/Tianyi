# DMD2

Apply the [DMD2 four-step LoRA](https://huggingface.co/tianweiy/DMD2/tree/be22767697a1f3ca656b73c776e15fa335c86c6c) to the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38). On one A100, the FP16 pipeline generates 1024 × 1024 images at LCM timesteps 999, 749, 499 and 249, with CFG 0.

```sh
bash tianyi/models/dmd2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 evaluation/geneval/evaluate.py --model dmd2
```

The 100-image [GenEval evaluation](../../../evaluation/geneval/) scored **0.9**: 80/80 single-object prompts and 16/20 two-object prompts.
