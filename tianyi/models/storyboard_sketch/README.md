# Storyboard Sketch

Generate a single image on an A100.

```sh
bash tianyi/models/storyboard_sketch/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/storyboard_sketch/bench.png
```

The run applied the LoRA at its default scale of 1.0 to SDXL Base 1.0 in FP16 on CUDA. It generated 512 × 512 images in 20 steps with guidance scale 5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/blink7630/storyboard-sketch/tree/be328fecdfe3fb053a500376283013f34f99eebb) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model storyboard_sketch
```

The archived results give 49/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.40625**. [GenEval protocol](../../../evaluation/geneval/README.md)
