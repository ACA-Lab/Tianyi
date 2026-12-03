# Stable Diffusion 3.5 Large

Generate a 1024 × 1024 image on one 40 GB A100 with the SD3.5 Large transformer, two CLIP encoders, the full T5 encoder and the bundled VAE. The benchmark used FP16, 28 FlowMatch Euler steps with shift 3, guidance scale 4.5 and a seeded CPU noise generator. All 28 inference files in the pinned Stability AI release match the ModelScope snapshot used for the benchmark. [Hugging Face release](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/tree/ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f) · [ModelScope release](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large/files?Revision=fb4d51964b8960db21fe289a1bd2cf9da513d6a5) · [Generation settings](config.json)

Request access to the Stability AI repository and sign in to Hugging Face on the host. The Docker launcher mounts your Hugging Face cache and downloads the model on first use. [Model access and license](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)

```bash
bash tianyi/models/stable_diffusion_3_5_large/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_3_5_large/bench.png
```

The archived 100-image GenEval run scored **0.9**. The official evaluator marked 80 of 80 single-object prompts and 16 of 20 two-object prompts correct. Run the full evaluation from the repository root. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model stable_diffusion_3_5_large
```

## Full GenEval

M001918 used the same checkpoint revision and generation settings with all 553 GenEval prompts. Its mean across the six GenEval categories was **0.7050479977075722**. This command reproduces the GenEval portion of the archived run, which also generated images for PartiPrompts and COCO.

```bash
python3 evaluation/geneval/evaluate.py --model stable_diffusion_3_5_large --full
```
