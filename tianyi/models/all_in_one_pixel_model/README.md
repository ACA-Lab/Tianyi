# All-In-One Pixel Model

Generate a single image on an A100.

```sh
bash tianyi/models/all_in_one_pixel_model/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/all_in_one_pixel_model/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/PublicPrompts/All-In-One-Pixel-Model/tree/b4330356edc9eaeb98571c144e8bbabe8bb15897) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model all_in_one_pixel_model
```

The archived results give 78/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.6125**. [GenEval protocol](../../../evaluation/geneval/README.md)
