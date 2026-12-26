# StudioGhibli.Redmond V2 on MLU590

[StudioGhibli.Redmond V2](https://huggingface.co/artificialguybr/StudioGhibli.Redmond-V2) applies a hand-drawn animation style to images generated with SDXL. The MLU590 runner shares the [LoRA and sampling settings](../../../models/studio_ghibli_redmond_v2/config.json) with A100. It generates 512 × 512 images with 20 Euler steps and guidance 5.0. The runner appends `, StdGBRedmAF, Studio Ghibli,` and uses the negative prompt from the author’s examples.

## Inference

Run from the repository root. The first run downloads SDXL Base 1.0 and the LoRA from Hugging Face. Both platforms use a CPU generator for the initial noise, run the UNet in FP16 and decode in FP32.

```bash
bash tianyi/platforms/MLU_590/studio_ghibli_redmond_v2/run.sh \
    --prompt 'a hillside village at dusk' --seed 42 \
    --output /outputs/studio_ghibli_redmond_v2/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.58750** on MLU590 and **0.61250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model studio_ghibli_redmond_v2
```
