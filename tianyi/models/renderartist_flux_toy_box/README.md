# FLUX Toy Box LoRA

Apply the Toy Box LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/renderartist/toyboxflux/tree/bd130738659a807465f27d09cbd1718a27c9d8e0) · [Sampling settings](config.json)

```sh
bash tianyi/models/renderartist_flux_toy_box/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/renderartist_flux_toy_box/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.91875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model renderartist_flux_toy_box
```
