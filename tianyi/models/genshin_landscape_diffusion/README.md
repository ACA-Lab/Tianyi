# Genshin Landscape Diffusion

Generate an image on one A100.

```sh
bash tianyi/models/genshin_landscape_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/genshin_landscape_diffusion/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's DDIMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/Apocalypse-19/Genshin-Landscape-Diffusion/tree/74388a13f4c70119f2e44e8c9a30d090e658451b) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model genshin_landscape_diffusion
```

The archived detector scored 78/80 for single objects and 10/20 for two objects. The mean category accuracy is **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)
