# A Certainty

Generate a single image on an A100.

```sh
bash tianyi/models/a_certainty/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/a_certainty/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/JosephusCheung/ACertainty/tree/43955a542fa0c6a2c7265e62684e9949917433f7) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model a_certainty
```

The archived results give 75/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.69375**. [GenEval protocol](../../../evaluation/geneval/README.md)
