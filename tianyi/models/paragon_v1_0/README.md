# Paragon v1.0

Generate a single image on an A100.

```sh
bash tianyi/models/paragon_v1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/paragon_v1_0/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the EulerAncestralDiscrete scheduler, 30 steps, guidance scale 7 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/SG161222/Paragon_V1.0/tree/a14527663e4c65e4af9095008a9973db1b23d2f5) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model paragon_v1_0
```

The archived results give 79/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
