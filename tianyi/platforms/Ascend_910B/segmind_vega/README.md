# Segmind Vega on Ascend 910B

[Segmind Vega](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40) uses 50 Euler steps at 512 × 512 with guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/segmind_vega/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.58125**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model segmind_vega
```
