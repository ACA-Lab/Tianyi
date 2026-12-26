# Pola Photo FLUX on MLU590

[Pola Photo FLUX](https://huggingface.co/alvdansen/pola-photo-flux/tree/9360b1a58aa450d9609c06cda7e7e1510a77b506) is a FLUX.1-dev LoRA that gives images the soft colors of instant film. The [A100 configuration](../../../models/pola_photo_flux/config.json) uses 20 steps at guidance 3.5, a 256-token T5 limit and 512 × 512 output.

## Inference

The first run downloads the base model from ModelScope and the LoRA from Hugging Face. The MLU runs each component in BF16 and keeps inactive components in host memory. Both platforms use their native random generator with the same seed.

```sh
bash tianyi/platforms/MLU_590/pola_photo_flux/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on the CPU. With seeds 42–141, the mean over the two categories was **0.8875** on MLU590 and **0.89375** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pola_photo_flux
```
