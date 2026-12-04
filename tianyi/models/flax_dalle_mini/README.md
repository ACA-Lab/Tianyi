# Flax Community DALL·E Mini

This is the August 2021 Flax BART release. The A100 run sampled 256 image tokens from the FP16 model and decoded them with the original VQGAN to produce 256 × 256 images. [Checkpoint](https://huggingface.co/flax-community/dalle-mini/tree/dd70b87b3a1cd945142036e7b9a50093796e7299) · [Decoder weights](https://huggingface.co/flax-community/vqgan_f16_16384/tree/38503412bfd13702a4a96b986366a86a62eb322d)

```bash
bash tianyi/models/flax_dalle_mini/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flax-dalle-mini.png
python3 evaluation/geneval/evaluate.py --model flax_dalle_mini
```

The archived GenEval100 score is **0.19375**, with 27 of 80 single-object prompts and 1 of 20 two-object prompts correct.
