# Ponpoke FLUX.2 Klein 4B text encoder on Ascend 910B

The first run downloads the [Ponpoke encoder](https://huggingface.co/ponpoke/flux2-klein-4b-uncensored-text-encoder) and [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). Sampling takes four steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/ponpoke_flux2_klein_4b_text_encoder/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both 910B and A100 scored 0.95 on the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ponpoke_flux2_klein_4b_text_encoder
```
