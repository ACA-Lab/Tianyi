# Counterfeit v2.0

Generate a single image on an A100.

```sh
bash tianyi/models/counterfeit_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_v2_0/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/gsdf/Counterfeit-V2.0/tree/8bcd697e7e6e5f5455fe647b74752c4df8b286be) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model counterfeit_v2_0
```

The archived results give 74/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.6875**. [GenEval protocol](../../../evaluation/geneval/README.md)
