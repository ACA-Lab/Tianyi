# FLUX Realism LoRA

Apply the Realism LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 2 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/VideoAditor/Flux-Lora-Realism/tree/50072ae210ff40b5763517864be0bcc9aeeb5f46) · [Sampling settings](config.json)

```sh
bash tianyi/models/videoaditor_flux_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/videoaditor_flux_realism/bench.png
```

GenEval accepted 26/80 single-object images and 0/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.1625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model videoaditor_flux_realism
```
