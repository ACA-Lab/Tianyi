# FLUX Realism LoRA

The VideoAditor LoRA adds photographic detail to FLUX.1-dev images.

## Inference

The first run downloads FLUX.1-dev from ModelScope and the adapter from Hugging Face. The pipeline uses BF16 with model CPU offload, 512 × 512 pixels, 2 steps and a 256-token T5 limit. Guidance is 3.5 with a CUDA generator. [Adapter](https://huggingface.co/VideoAditor/Flux-Lora-Realism/tree/50072ae210ff40b5763517864be0bcc9aeeb5f46) · [Sampling settings](config.json)

```sh
bash tianyi/models/videoaditor_flux_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/videoaditor_flux_realism/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The final score averages six category accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model videoaditor_flux_realism --full
```
