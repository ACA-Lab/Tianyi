# SD WikiArt v2 on MLU590

[SD WikiArt v2](https://huggingface.co/valhalla/sd-wikiart-v2/tree/03ed7e307e3d6b3be59224992c4a6cec7aabecea) generates paintings and illustrations from text. The launcher uses the Diffusers checkpoint and PNDM scheduler from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/sd_wikiart_v2/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/sd_wikiart_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_wikiart_v2/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.63125** on MLU590 and **0.63125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd_wikiart_v2
```
