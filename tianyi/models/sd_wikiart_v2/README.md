# SD WikiArt v2

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/valhalla/sd-wikiart-v2/tree/03ed7e307e3d6b3be59224992c4a6cec7aabecea) · [Generation settings](config.json)

```bash
bash tianyi/models/sd_wikiart_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_wikiart_v2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.63125**, with 77 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sd_wikiart_v2
```
