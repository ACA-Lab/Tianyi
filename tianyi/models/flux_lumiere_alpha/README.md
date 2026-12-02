# FLUX.1 Lumière Alpha

Generate a 1024 × 1024 image with the Lumière Alpha transformer and the FLUX.1-dev text encoders and VAE. The A100 benchmark loaded the FP8 transformer checkpoint into FP16, sampled 28 FlowMatch Euler steps with shift 1 and guidance scale 3.5, and decoded the latents in FP32. Noise comes from a seeded CPU generator. [Lumière checkpoint](https://huggingface.co/aixonlab/flux.1-lumiere-alpha/tree/11735b8d6804fd12da2d1f3cb40e94ada5148709) · [FLUX.1-dev release](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [Generation settings](config.json)

```bash
bash tianyi/models/flux_lumiere_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lumiere_alpha/bench.png
```

Run all 100 GenEval prompts from the repository root. The official evaluator marked 78 of 80 single-object prompts and 16 of 20 two-object prompts correct, giving a score of **0.8875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model flux_lumiere_alpha
```
