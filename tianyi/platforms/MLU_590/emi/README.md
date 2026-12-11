# Emi on MLU590

Emi is AI Picasso's SDXL model for text-to-image generation. Both platforms use FP16, 50 Euler steps, guidance 7.5 and a CPU generator for 512 × 512 images. The empty negative prompt stays explicit so the text encoders run for both guidance branches. [Generation settings](../../../models/emi/config.json)

Request access to the model on Hugging Face and log in on the host before the first run. The shared MLU590 image downloads the pinned components into the mounted cache. [Model access](https://huggingface.co/aipicasso/emi)

```bash
bash tianyi/platforms/MLU_590/emi/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/emi/bench.png
```

Both platforms scored **0.6000** on the 100-prompt GenEval subset. [GenEval protocol](../../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model emi
```
