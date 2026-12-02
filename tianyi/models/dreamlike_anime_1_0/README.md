# Dreamlike Anime 1.0

Generate a single image on an A100.

```sh
bash tianyi/models/dreamlike_anime_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamlike_anime_1_0/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 25 steps, guidance scale 7.5, DDIMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/dreamlike-art/dreamlike-anime-1.0/tree/dd5f188f512fc922786abf5efcec25d5f807dd1e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model dreamlike_anime_1_0
```

The archived results give 77/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.73125**. [GenEval protocol](../../../evaluation/geneval/README.md)
