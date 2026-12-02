# OpenDalle v1.1

Generate a single image on an A100.

```sh
bash tianyi/models/open_dalle_v1_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/open_dalle_v1_1/bench.png
```

The retained run loaded the Diffusers components in FP16. It generated 768 × 768 images with Euler ancestral sampling, 20 steps, guidance scale 7 and a CUDA generator. The negative prompt is fixed in the configuration. [Published model](https://huggingface.co/dataautogpt3/OpenDalleV1.1/tree/0156da6857f31bece76ff5a847fe51bce0f81e0a) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model open_dalle_v1_1
```

The archived results give 79/80 correct single-object prompts and 17/20 correct two-object prompts. The mean of the two category accuracies is **0.91875**. A separate run with FP32, 1024 × 1024 images and 25 steps scored 0.925. [GenEval protocol](../../../evaluation/geneval/README.md)
