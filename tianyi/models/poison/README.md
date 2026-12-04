# Poison

The A100 run used the checkpoint's embedded text encoder, UNet and VAE in FP16. It generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator. [Checkpoint](https://huggingface.co/Fansy/poison/tree/ed00a1a3300ecb30b15cea033f0268522ab19b51) · [SD 1.5 pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc) · [Sampling settings](config.json)

```bash
bash tianyi/models/poison/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/poison/bench.png
python3 evaluation/geneval/evaluate.py --model poison
```

The archived GenEval100 score is **0.7375**, with 74 of 80 single-object prompts and 11 of 20 two-object prompts correct.
