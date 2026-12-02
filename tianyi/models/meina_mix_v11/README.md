# MeinaMix v11

The archived A100 run loaded the released UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Meina/MeinaMix_V11/tree/2db85a2712983313dfe3e251f81e0023d775ee0a) · [Generation settings](config.json)

```bash
bash tianyi/models/meina_mix_v11/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/meina_mix_v11/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.73125**, with 77 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model meina_mix_v11
```
