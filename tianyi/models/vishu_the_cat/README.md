# Vishu the Cat

[Vishu the Cat](https://huggingface.co/Apocalypse-19/Vishu-the-Cat/tree/a25c72318a87d57fd8e3ee8b485081e4b5355aa6)
is a DreamBooth fine-tune of Stable Diffusion 2.1 Base. The author's
examples use 50 steps and guidance 7.5. The [pipeline](config.json) uses
PNDM at 512 × 512 in FP16 and a CPU generator for the initial noise.

## Inference

```bash
bash tianyi/models/vishu_the_cat/run.sh \
    --prompt 'a photo of vishu cat by a window' --seed 42 --output /outputs/vishu_the_cat/cat.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The A100 scored **0.74375**, with 79 of 80
single-object and 10 of 20 two-object prompts correct.

```bash
python3 evaluation/geneval/evaluate.py --model vishu_the_cat
```
