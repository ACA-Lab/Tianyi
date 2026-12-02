# Archfey Anime

Generate a single image on an A100.

```sh
bash tianyi/models/archfey_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/archfey_anime/bench.png
```

The archived run loaded a named LoRA at scale 1.0 on SDXL Base 1.0 in FP16. It used 768 × 768 images, 20 steps, guidance scale 5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/archfey_anime/tree/d0781106c0b245de3527dfe63e73897c4672290b) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model archfey_anime
```

The archived results give 73/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.68125**. [GenEval protocol](../../../evaluation/geneval/README.md)
