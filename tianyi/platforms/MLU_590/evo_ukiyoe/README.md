# Evo-Ukiyoe v1 (M001767)

Accept the [Japanese SDXL access terms](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl) and export `HF_TOKEN` before the first download. The four UNets merge on CPU. Sampling uses MLU590 with model CPU offload and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/evo_ukiyoe/run.sh --prompt 'a photo of a bench' --output /outputs/ukiyoe.png
python3 evaluation/geneval/evaluate_MLU590.py --model evo_ukiyoe
```

The archived MLU590 GenEval100 score was **0.60000**. The evaluation uses the first 100 official prompts and seeds 42–141.
