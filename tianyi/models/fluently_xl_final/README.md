# Fluently XL Final

Fluently XL Final is a text-to-image checkpoint based on SDXL. Accept the
model license on Hugging Face and set `HF_TOKEN` before the first download.

```sh
bash tianyi/models/fluently_xl_final/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fluently_xl_final/bench.png
```

The benchmark uses FP16, 768 × 768 output, 25 Euler ancestral steps, guidance
5, a GPU generator and the negative prompt from the model card.
See the [published checkpoint](https://huggingface.co/fluently/Fluently-XL-Final/tree/702ff88eefe04510f69707bb7bb960408b2674be) and [sampling parameters](config.json).

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model fluently_xl_final
```

The mean category accuracy is **0.925**.
[GenEval protocol](../../../evaluation/geneval/README.md)
