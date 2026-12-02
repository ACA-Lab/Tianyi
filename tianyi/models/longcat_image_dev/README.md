# LongCat-Image-Dev

The archived A100 run used the LongCat-Image-Dev transformer, Qwen2.5-VL encoder, tokenizer, processor and VAE from this release. It generated 1344 × 768 images in BF16 with model CPU offload, 50 flow-matching Euler steps, guidance scale 4 and a CPU random generator. CFG renormalization was enabled and each GenEval prompt was used verbatim. [Model release](https://huggingface.co/meituan-longcat/LongCat-Image-Dev/tree/36a7c435b5e3f707bb23507327460b01158051ba) · [Generation settings](config.json)

```bash
bash tianyi/models/longcat_image_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/longcat_image_dev/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.925**, with 76 of 80 single-object prompts and 18 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model longcat_image_dev
```
