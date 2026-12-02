# Shakker FLUX One-Click Creative Template

Generate an image with the One-Click Creative Template LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-One-Click-Creative-Template/tree/afbc18d632453e452a6baf0a0cc7bbd8a2d7e155) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_creative_template/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_creative_template/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 76/80 single-object and 15/20 two-object images, yielding mean category accuracy **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_creative_template
```
