# Mickey 1928 on MLU590

[Mickey 1928](https://huggingface.co/Pclanglais/Mickey-1928) applies a monochrome, early cartoon style to SDXL images. The MLU590 runner shares the [LoRA and sampling settings](../../../models/mickey_1928/config.json) with A100. It generates 512 × 512 images with 50 Euler steps and guidance 7.5. The runner uses the default LoRA scale of 1.0 and leaves the prompt unchanged.

## Inference

Run from the repository root. The first run downloads SDXL Base 1.0 and the LoRA from Hugging Face. Both platforms use a CPU generator for the initial noise, run the UNet in FP16 and decode in FP32.

```bash
bash tianyi/platforms/MLU_590/mickey_1928/run.sh \
    --prompt 'a sailboat in a harbor' --seed 42 \
    --output /outputs/mickey_1928/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.31875** on MLU590 and **0.31250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mickey_1928
```
