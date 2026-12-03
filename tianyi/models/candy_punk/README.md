# CandyPunk

Load the `CandyPunk` embedding and use its token in a prompt on one A100.

```sh
bash tianyi/models/candy_punk/run.sh --prompt 'a small castle on a hill, CandyPunk, detailed illustration' --seed 42 --output /outputs/candy_punk/castle.png
```

The archived run loaded `CandyPunk.pt` into the FP16 Stable Diffusion 2.1 base. It used four DDIM steps, guidance 7.5 and a seeded CUDA generator for 512 × 512 images. [Published embedding](https://huggingface.co/Conflictx/CandyPunk/tree/591e3be7dc44b93f92ac228d8dd1197bd319a74f) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files) · [Frozen parameters](config.json)

Generate and score the 100 official GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model candy_punk
```

The archived benchmark loaded the embedding and kept the official prompts verbatim. None contained the learned token `CandyPunk`, so the score measures object generation without activating this style. The original detector recorded 17/80 for single objects and 0/20 for two objects, for a mean category accuracy of **0.10625**. [GenEval protocol](../../../evaluation/geneval/README.md)
