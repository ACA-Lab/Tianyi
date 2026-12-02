# Drawatoon v1

The A100 run used the author’s PixArt transformer and kept its text-box, character-box and reference-image lists empty for each prompt. It generated 512 × 512 images in BF16 with 30 DPM-Solver++ steps, guidance scale 4.5 and a seeded CUDA generator. The fixed negative prompt is recorded in the configuration. [Model release](https://huggingface.co/fumeisama/drawatoon-v1/tree/7cc95bd28a2e5d7dc25da27e768dad8acc04b77d) · [Licensed transformer implementation](https://huggingface.co/fumeisama/drawatoon-v1/blob/7cc95bd28a2e5d7dc25da27e768dad8acc04b77d/transformer/pixart_transformer_modified.py) · [Generation settings](config.json)

```bash
bash tianyi/models/drawatoon_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/drawatoon_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.55625**, with 65 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model drawatoon_v1
```
