# MosaicArt on MLU590

MosaicArt is a Stable Diffusion checkpoint for mosaic-style images. This entry loads the author's native Diffusers files in FP16. The A100 GenEval recipe uses 512 × 512 pixels, 50 DDIM steps with v-prediction, guidance 7.5 and a seeded CPU generator. [Checkpoint](https://huggingface.co/Guizmus/MosaicArt/tree/7089e2a9dce808bcf792d8303cb46095031ae8bf)

## Inference

```sh
tianyi/platforms/MLU_590/mosaic_art/run.sh \
    --prompt 'a mosaic of a city skyline' --seed 42 --output /outputs/mosaic.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mosaic_art
```
