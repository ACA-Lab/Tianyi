# Karlo v1 Alpha on Ascend 910B

[Karlo v1 Alpha](https://huggingface.co/kakaobrain/karlo-v1-alpha) uses 25 prior steps, 50 decoder steps and 7 super-resolution steps to produce a 512 × 512 image.

```bash
bash tianyi/platforms/Ascend_910B/karlo_v1_alpha/run.sh --prompt 'A glass bowl of ripe peaches on a wooden table' --seed 42 --output /outputs/karlo_v1_alpha.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model karlo_v1_alpha
```
