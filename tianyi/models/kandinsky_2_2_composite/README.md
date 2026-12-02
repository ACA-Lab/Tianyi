# Kandinsky 2.2 Composite

The archived model combined the publisher’s separately released prior and decoder. It generated 512 × 512 images in FP16 on one A100 using a seeded CPU generator, with 25 prior steps at guidance scale 1 and 50 decoder steps at guidance scale 7.5. [Prior release](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior/tree/9fc51ad5732afc5d031724219d22e6c42179c5a8) · [Decoder release](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder/tree/9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3) · [Generation settings](config.json)

```bash
bash tianyi/models/kandinsky_2_2_composite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kandinsky_2_2_composite/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6125**, with 74 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model kandinsky_2_2_composite
```
