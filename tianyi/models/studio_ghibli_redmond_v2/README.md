# StudioGhibli.Redmond V2

[StudioGhibli.Redmond V2](https://huggingface.co/artificialguybr/StudioGhibli.Redmond-V2/tree/303da5a04027e0a1095fcf088bed56d2c0e7314f) applies a hand-drawn animation style to images generated with SDXL. It uses SDXL Base 1.0 with 20 Euler steps, guidance 5.0 and 512 × 512 output. The runner appends `, StdGBRedmAF, Studio Ghibli,` and uses the negative prompt from the author’s examples. Both platforms use a CPU generator for the initial noise.

## Inference

```bash
bash tianyi/models/studio_ghibli_redmond_v2/run.sh --prompt 'a hillside village at dusk' --seed 42 --output /outputs/studio_ghibli_redmond_v2/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.61250** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model studio_ghibli_redmond_v2
```
