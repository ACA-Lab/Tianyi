# MergeStove 2.5D

Generate a single image on an A100.

```sh
bash tianyi/models/mergestove_2_5d/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mergestove_2_5d/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, EulerAncestralDiscreteScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/LieDeath/MergeStove2.5D/tree/d99c2c327b384ef1f3a7e28d6428a55d986d0d53) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model mergestove_2_5d
```

The archived results give 77/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.73125**. [GenEval protocol](../../../evaluation/geneval/README.md)
