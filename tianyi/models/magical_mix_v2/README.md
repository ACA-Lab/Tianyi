# MagicalMix v2

The archived A100 run used the released single-file checkpoint, its VAE and a separate CLIP encoder. It produced 512 × 512 images in FP16 with 20 DPM2 ancestral steps, guidance scale 7 and a seeded CUDA generator. [Model release](https://huggingface.co/mekabu/MagicalMix_v2/tree/8154b4bf3b9798bed2d71c50645222a6b0a526f0) · [Generation settings](config.json)

```bash
bash tianyi/models/magical_mix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/magical_mix_v2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.69375**, with 79 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model magical_mix_v2
```
