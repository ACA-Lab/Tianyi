# Mickey 1928

[Mickey 1928](https://huggingface.co/Pclanglais/Mickey-1928/tree/e4700b8de64b68371bf3f6b2cf408ddcd32d8d01) applies a monochrome, early cartoon style to SDXL images. It uses SDXL Base 1.0 with 50 Euler steps, guidance 7.5 and 512 × 512 output. The runner uses the default LoRA scale of 1.0 and leaves the prompt unchanged. Both platforms use a CPU generator for the initial noise.

## Inference

```bash
bash tianyi/models/mickey_1928/run.sh --prompt 'a sailboat in a harbor' --seed 42 --output /outputs/mickey_1928/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.31250** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model mickey_1928
```
