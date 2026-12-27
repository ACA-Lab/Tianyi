# Ponpoke FLUX.2 Klein 9B text encoder on Ascend 910B

The first run downloads the [Ponpoke encoder](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder) and [FLUX.2 Klein 9B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1). Sampling takes four steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/ponpoke_flux2_klein_9b_text_encoder/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both 910B and A100 scored 0.96875 on the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ponpoke_flux2_klein_9b_text_encoder
```
