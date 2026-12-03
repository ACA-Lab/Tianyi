# FLUX Animation2K LoRA

Apply the Animation2K LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/nerijs/animation2k-flux/tree/f6e499a1b99a962979e043a26b086640d0961189) · [Sampling settings](config.json)

```sh
bash tianyi/models/nerijs_flux_animation2k/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nerijs_flux_animation2k/bench.png
```

GenEval accepted 77/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.93125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nerijs_flux_animation2k
```
