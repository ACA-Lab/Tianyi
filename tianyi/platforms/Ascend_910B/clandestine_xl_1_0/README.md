# Clandestine XL 1.0 on Ascend 910B

[Clandestine XL 1.0](https://huggingface.co/yodayo-ai/clandestine-xl-1.0/tree/28b7fcc69971b5da1d01ced0be17c67ec9078a07) uses 50 Euler steps at 512 × 512 with guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/clandestine_xl_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.6125**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model clandestine_xl_1_0
```
