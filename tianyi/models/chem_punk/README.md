# ChemPunk

Load the `ChemPunk` embedding and use its token in a prompt on one A100.

```sh
bash tianyi/models/chem_punk/run.sh --prompt 'a small castle on a hill, ChemPunk, detailed illustration' --seed 42 --output /outputs/chem_punk/castle.png
```

The archived run loaded `ChemPunk-96.pt` into the FP16 Stable Diffusion 2.1 base. It used four DDIM steps, guidance 7.5 and a seeded CUDA generator for 512 × 512 images. [Published embedding](https://huggingface.co/Conflictx/Chempunk/tree/55a685530db700b13eb979cea68dda32a6e82cb6) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files) · [Frozen parameters](config.json)

Generate and score the 100 official GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model chem_punk
```

The archived benchmark loaded the embedding and kept the official prompts verbatim. None contained the learned token `ChemPunk`, so the score measures object generation without activating this style. The original detector recorded 17/80 for single objects and 0/20 for two objects, for a mean category accuracy of **0.10625**. [GenEval protocol](../../../evaluation/geneval/README.md)
