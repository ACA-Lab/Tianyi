# Animagine XL 3.0 Base

Generate a single image on an A100.

```sh
bash tianyi/models/animagine_xl_3_0_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_0_base/bench.png
```

The archived run generated 768 × 768 images in FP16 with 20 steps, guidance scale 7, a CUDA generator and the EulerAncestralDiscreteScheduler scheduler. The negative prompt is fixed in the configuration. [Published model](https://huggingface.co/cagliostrolab/animagine-xl-3.0-base/tree/ea805598f9b809f2f094299ac9b648ac24f36785) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model animagine_xl_3_0_base
```

The archived results give 75/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)
