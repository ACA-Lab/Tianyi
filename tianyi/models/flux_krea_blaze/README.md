# FLUX Krea BLAZE

This A100 configuration follows the [author's two-stage workflow](https://huggingface.co/MintLab/FLUX-Krea-BLAZE/tree/da71eb70d559ac270634bb4258735e0f5364cb6c). It uses an eight-step UniPC schedule with a latent upscale and noise injection between the two halves. The saved image is 1920 × 1088.

```bash
bash tianyi/models/flux_krea_blaze/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_krea_blaze/bench.png
```

The 100-prompt evaluation scored 0.91875 on one A100 (M001276-t2i-20).

```bash
python3 evaluation/geneval/evaluate.py --model flux_krea_blaze
```
