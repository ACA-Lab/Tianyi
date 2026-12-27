# InvSR on Ascend 910B

Run [InvSR](https://huggingface.co/OAOA/InvSR) with [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) for 4× super-resolution. Use `--variant diftune` for the second noise predictor.

```bash
bash tianyi/platforms/Ascend_910B/invsr/run.sh --image /workspace/tianyi/models/invsr/bench-128.png --output /outputs/restored.png --variant v5 --seed 42
```

Measure RGB PSNR for both predictors on 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/sources.jsonl).

```bash
python3 -m evaluation.invsr.evaluate_ascend910b --model invsr
```
