# Anything v5

The archived A100 run used the released Diffusers checkpoint and decoded its latents in FP32. It generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/stablediffusionapi/anything-v5/tree/095f2abb647d239d7988e34ea236d20153f11573) · [Generation settings](config.json)

```bash
bash tianyi/models/anything_v5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_v5/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.75**, with 76 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model anything_v5
```
