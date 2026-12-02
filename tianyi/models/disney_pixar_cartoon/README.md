# Disney Pixar Cartoon

Generate a single image on an A100.

```sh
bash tianyi/models/disney_pixar_cartoon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/disney_pixar_cartoon/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/stablediffusionapi/disney-pixar-cartoon/tree/f1c0c890f17b66ac9c5d16c3024a22a532d44d40) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model disney_pixar_cartoon
```

The archived results give 74/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.5875**. [GenEval protocol](../../../evaluation/geneval/README.md)
