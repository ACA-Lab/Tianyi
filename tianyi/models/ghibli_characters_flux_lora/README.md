# Ghibli Characters FLUX LoRA

Generate a single image on an A100.

```sh
bash tianyi/models/ghibli_characters_flux_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ghibli_characters_flux_lora/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora/tree/ed846114c71efc525e7f5a51e274dc976bb970a8) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model ghibli_characters_flux_lora
```

The archived results give 77/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.83125**. [GenEval protocol](../../../evaluation/geneval/README.md)
