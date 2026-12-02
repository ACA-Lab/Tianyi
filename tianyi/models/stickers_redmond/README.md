# StickersRedmond

Generate a single image on an A100.

```sh
bash tianyi/models/stickers_redmond/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stickers_redmond/bench.png
```

The run applied the LoRA at its default scale of 1.0 to SDXL Base 1.0 in FP16 on CUDA. It generated 512 × 512 images in 20 steps with guidance scale 5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/artificialguybr/StickersRedmond/tree/014e8d6a07421c1f9f29c5f8c9ab91a31bb36ec6) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model stickers_redmond
```

The archived results give 36/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.3**. [GenEval protocol](../../../evaluation/geneval/README.md)
