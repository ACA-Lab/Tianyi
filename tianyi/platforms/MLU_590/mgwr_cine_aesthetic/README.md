# Cine Aesthetic on MLU590

[This LoRA](https://huggingface.co/mgwr/Cine-Aesthetic/tree/5295cc0ff8bb6f05a2ede74be4750adfaafc10ac)
adds a cinematic look to FLUX.1-dev images. The launcher adds
the `mgwr/cine` trigger to each prompt.

## Inference

The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
and applies the LoRA at strength 0.8. Sampling uses BF16, 512 × 512 pixels,
20 steps and guidance 3.5. Idle components move to host memory.

```bash
bash tianyi/platforms/MLU_590/mgwr_cine_aesthetic/run.sh \
    --prompt 'a tram crossing a bridge at dusk' --seed 42 --output /outputs/mgwr_cine_aesthetic.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and
device seeds 42–141. The score averages single-object and two-object accuracy.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mgwr_cine_aesthetic
```
