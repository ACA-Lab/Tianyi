# Shakker FLUX Logo Design

Generate an image with the Logo Design LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Logo-Design/tree/3c09a22c71712dabcaaa8decadf73283419c4705) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_logo_design/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_logo_design/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 74/80 single-object and 14/20 two-object images, yielding mean category accuracy **0.8125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_logo_design
```
