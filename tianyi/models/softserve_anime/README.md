# Softserve Anime

Generate a single image on an A100.

```sh
bash tianyi/models/softserve_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/softserve_anime/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/softserve_anime/tree/ead1ecbc8f406d3fa1918f61661c7bfec30ce7b3) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model softserve_anime
```

The archived results give 74/80 correct single-object prompts and 12/20 correct two-object prompts. The mean of the two category accuracies is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
