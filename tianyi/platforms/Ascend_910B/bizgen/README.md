# BizGen SPO on Ascend 910B

The first run downloads the [SPO checkpoint](https://huggingface.co/PYY2001/BizGen/tree/daf08c54e880b5e503b4bc41d0d1b51b115c354f/spo). Sampling uses 50 Euler steps at 512 × 512.

```bash
tianyi/platforms/Ascend_910B/bizgen/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model bizgen
```
