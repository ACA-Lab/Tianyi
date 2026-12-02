# majicMIX realistic v6

Generate a single image on an A100.

```sh
bash tianyi/models/majicmix_realistic_v6/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/majicmix_realistic_v6/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, EulerDiscreteScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/digiplay/majicMIX_realistic_v6/tree/9bbbcd21c37659334a0c6229935dcde88b7858b7) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model majicmix_realistic_v6
```

The archived results give 78/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)
