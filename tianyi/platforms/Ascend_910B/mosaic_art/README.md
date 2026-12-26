# MosaicArt on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Guizmus/MosaicArt) and [A100 settings](../../../models/mosaic_art/config.json).

```bash
bash tianyi/platforms/Ascend_910B/mosaic_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mosaic_art/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model mosaic_art
```
