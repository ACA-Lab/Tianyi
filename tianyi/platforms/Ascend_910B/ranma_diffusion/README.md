# Ranma Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/tashachan28/ranma_diffusion/tree/ac05508a09239607526a61ffcbe5c9482ffff635) and [A100 settings](../../../models/ranma_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ranma_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.7625**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ranma_diffusion
```
