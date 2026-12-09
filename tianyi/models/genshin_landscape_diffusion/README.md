# Genshin Landscape Diffusion

This DreamBooth checkpoint generates landscapes in the style of Genshin Impact. The runner adds the author's `ggenshin landscape` phrase to the prompt.

```sh
bash tianyi/models/genshin_landscape_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/genshin_landscape_diffusion/bench.png
```

The FP16 pipeline encodes text on the CPU and generates 512 × 512 images on one A100. It uses 50 DDIM steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/Apocalypse-19/Genshin-Landscape-Diffusion/tree/74388a13f4c70119f2e44e8c9a30d090e658451b) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model genshin_landscape_diffusion
```

The aligned 100-prompt run scored **0.54375** on both A100 and C500. [GenEval protocol](../../../evaluation/geneval/README.md)
