# OpenFLUX.1 FP8

Generate 1024 × 1024 images on one A100 with ComfyUI 0.18.5, 28 Euler steps and the simple schedule. The sampler applies classic CFG 3.5 with an encoded negative prompt: `blurry, low quality, distorted, watermark, text`. [Checkpoint](https://huggingface.co/ostris/OpenFLUX.1/tree/fb984a0999ba79021827357f178f82062bc7a436) · [Workflow](workflow.json)

```sh
bash tianyi/models/openflux_1_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openflux_1_fp8/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openflux_1_fp8
```
