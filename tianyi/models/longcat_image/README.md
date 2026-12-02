# LongCat-Image

The archived A100 run used the LongCat-Image transformer, Qwen2.5-VL encoder, tokenizer, processor and VAE from this release. It generated 1344 × 768 images in BF16 with model CPU offload, 50 flow-matching Euler steps, guidance scale 4 and a CPU random generator. CFG renormalization was enabled and each GenEval prompt was used verbatim. [Model release](https://huggingface.co/meituan-longcat/LongCat-Image/tree/d2ea50b79a930074c37b9b97ce45e3b2ea8cf4d8) · [Generation settings](config.json)

```bash
bash tianyi/models/longcat_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/longcat_image/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.95**, with 80 of 80 single-object prompts and 18 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model longcat_image
```
