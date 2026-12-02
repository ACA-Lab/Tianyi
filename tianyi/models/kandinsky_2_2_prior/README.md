# Kandinsky 2.2 Prior

This A100 benchmark evaluates the prior with the publisher’s Kandinsky 2.2 decoder. Both FP16 stages shared a seeded CPU generator. At 512 × 512 the prior used 50 steps at guidance scale 7.5 and the decoder used 100 steps at guidance scale 4. [Model release](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior/tree/9fc51ad5732afc5d031724219d22e6c42179c5a8) · [Decoder release](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder/tree/9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3) · [Generation settings](config.json)

```bash
bash tianyi/models/kandinsky_2_2_prior/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kandinsky_2_2_prior/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.775**, with 80 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model kandinsky_2_2_prior
```
