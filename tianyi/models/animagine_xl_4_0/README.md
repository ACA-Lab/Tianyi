# Animagine XL 4.0

Generate a single image on an A100.

```sh
bash tianyi/models/animagine_xl_4_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_4_0/bench.png
```

The archived run generated 768 × 768 images in FP16 with 20 steps, guidance scale 7, a CUDA generator and the EulerAncestralDiscreteScheduler scheduler. The negative prompt is fixed in the configuration. [Published model](https://huggingface.co/cagliostrolab/animagine-xl-4.0/tree/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model animagine_xl_4_0
```

The archived results give 70/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
