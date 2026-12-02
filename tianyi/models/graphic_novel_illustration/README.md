# Graphic Novel Illustration

Generate a single image on an A100.

```sh
bash tianyi/models/graphic_novel_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/graphic_novel_illustration/bench.png
```

The run applied the LoRA at its default scale of 1.0 to SDXL Base 1.0 in FP16 on CUDA. It generated 512 × 512 images in 20 steps with guidance scale 5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/blink7630/graphic-novel-illustration/tree/1b7b5299e288d4b5984b7244a033b0649b01541a) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model graphic_novel_illustration
```

The archived results give 79/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)
