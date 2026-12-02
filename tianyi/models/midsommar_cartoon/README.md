# Midsommar Cartoon

Generate a single image on an A100.

```sh
bash tianyi/models/midsommar_cartoon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midsommar_cartoon/bench.png
```

The archived run loaded a named LoRA at scale 1.0 on SDXL Base 1.0 in FP16. It used 768 × 768 images, 20 steps, guidance scale 5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/midsommarcartoon/tree/ee25b0353dae9bf19f5e3e733e651e7870020386) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model midsommar_cartoon
```

The archived results give 78/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.8625**. [GenEval protocol](../../../evaluation/geneval/README.md)
