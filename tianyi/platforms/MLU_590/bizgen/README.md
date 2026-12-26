# BizGen SPO on MLU590

[BizGen SPO](https://huggingface.co/PYY2001/BizGen/tree/daf08c54e880b5e503b4bc41d0d1b51b115c354f) is an SDXL model for generating commercial images from text. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. The launcher loads the FP16 pipeline from the `spo` directory.

```bash
bash tianyi/platforms/MLU_590/bizgen/run.sh \
    --prompt 'a perfume bottle on a marble table' --seed 42 --output /outputs/bizgen/sample.png
```

## GenEval

The [settings](../../../models/bizgen/config.json) match the A100 benchmark at 512 × 512 with 50 Euler steps, guidance 7.5 and seeds 42–141.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.82500** on MLU590 and **0.84375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bizgen
```
