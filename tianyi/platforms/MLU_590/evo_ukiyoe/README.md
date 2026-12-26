# Evo-Ukiyoe v1 on MLU590

[Evo-Ukiyoe](https://huggingface.co/SakanaAI/Evo-Ukiyoe-v1) generates ukiyo-e prints from text. The loader merges four SDXL denoisers on CPU and applies the Evo-Ukiyoe LoRA. Accept the [Japanese SDXL access terms](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl) and set `HF_TOKEN` before the first download.

## Inference

Sampling runs on MLU590 with 40 Euler steps and guidance 8. The pipeline moves idle components to host memory and uses a CPU generator for the initial noise.

```bash
bash tianyi/platforms/MLU_590/evo_ukiyoe/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/evo_ukiyoe/sample.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.60000** on MLU590 and **0.60625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model evo_ukiyoe
```
