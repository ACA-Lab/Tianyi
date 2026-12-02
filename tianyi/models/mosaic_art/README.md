# MosaicArt

The archived A100 run loaded the released Diffusers checkpoint in FP16. It generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Guizmus/MosaicArt/tree/7089e2a9dce808bcf792d8303cb46095031ae8bf) · [Generation settings](config.json)

```bash
bash tianyi/models/mosaic_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mosaic_art/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.59375**, with 75 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model mosaic_art
```
