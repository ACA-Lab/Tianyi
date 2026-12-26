# Monetico on Ascend 910B

[Monetico](https://huggingface.co/Collov-Labs/Monetico) generates a 512 × 512 image in 50 steps with the Meissonic cosine masking scheduler.

```bash
bash tianyi/platforms/Ascend_910B/monetico/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/monetico/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model monetico
```
