# HighRiseMixV2

HighRiseMixV2 is a Stable Diffusion 1.5 text-to-image checkpoint. The A100 run uses float16, 512 × 768 images, DPM++ 2M Karras, 25 steps, guidance 9 and CPU seeds. Model revisions and generation settings are in [config.json](config.json). [Model card](https://huggingface.co/0RisingStar0/HighRiseMixV2)

```bash
bash tianyi/models/highrise_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/highrise_mix/bench.png
```

Run from the repository root. The launcher builds the A100 inference image on first use. The checkpoint, CLIP text encoder, tokenizer and Stable Diffusion configuration are downloaded from Hugging Face and cached across runs.

The archived GenEval run scored **0.75625** on 100 images. To reproduce the complete evaluation, run `python3 evaluation/geneval/evaluate.py --model highrise_mix`. [Evaluation script](../../../evaluation/geneval/evaluate.py)
