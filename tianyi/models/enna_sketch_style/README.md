# Enna Sketch Style

Generate a single image on an A100.

```sh
bash tianyi/models/enna_sketch_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/enna_sketch_style/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/alvdansen/enna-sketch-style/tree/f120eac0e62de08243931b1e53c220f8077c8cf4) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model enna_sketch_style
```

The archived results give 79/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)
