# FLUX Dark Fantasy Illustration v2 LoRA

Apply the Dark Fantasy Illustration v2 LoRA to FLUX.1-dev on one A100. The archived settings used FP16 with model CPU offload and FP32 VAE decoding, 1024 × 1024 pixels and 28 steps. The active adapter scale was 1.2. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/nerijs/dark-fantasy-illustration-flux/tree/f683fc8437128a8c09c10d85ebc33e6c119470c8) · [Sampling settings](config.json)

```sh
bash tianyi/models/nerijs_flux_dark_fantasy/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nerijs_flux_dark_fantasy/bench.png
```

GenEval accepted 78/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nerijs_flux_dark_fantasy
```
