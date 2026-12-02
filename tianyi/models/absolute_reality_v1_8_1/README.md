# AbsoluteReality v1.8.1

Generate a single image on an A100.

```sh
bash tianyi/models/absolute_reality_v1_8_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/absolute_reality_v1_8_1/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/digiplay/AbsoluteReality_v1.8.1/tree/c8b43b47c1183704fce43d512d496304dc9c23df) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model absolute_reality_v1_8_1
```

The archived results give 80/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
