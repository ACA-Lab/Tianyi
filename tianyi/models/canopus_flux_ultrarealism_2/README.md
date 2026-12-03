# Canopus FLUX UltraRealism 2.0

Apply the Canopus LoRA to FLUX.1-dev in BF16 with model CPU offload on one A100. The archived run used 512 × 512 pixels, 20 steps, guidance 3.5 and a 256-token T5 limit. The model receives the original prompt. [Adapter](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-UltraRealism-2.0/tree/34a63fefe46adf114a0f18d811d75b9241da6b10) · [Sampling settings](config.json)

```sh
bash tianyi/models/canopus_flux_ultrarealism_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/canopus_flux_ultrarealism_2/bench.png
```

The official detector marked 79/80 single-object and 16/20 two-object images correct. The mean category accuracy for the archived 100 prompts was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model canopus_flux_ultrarealism_2
```
