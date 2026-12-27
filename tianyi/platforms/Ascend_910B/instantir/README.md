# InstantIR on Ascend 910B

Restore a photo with [InstantIR](https://huggingface.co/InstantX/InstantIR), [DINOv2](https://huggingface.co/facebook/dinov2-large) and the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

```sh
tianyi/platforms/Ascend_910B/instantir/run.sh --image /workspace/tianyi/models/instantir/bench-blurred.png \
    --prompt "Restore the photo and recover natural details." --seed 42 --output /outputs/restored.png
```

Run all 50 [ImgEdit](../../../../evaluation/imgedit/) requests in order. The VAE uses a single random stream seeded at 42 across requests. DDPM uses each request’s seed.

```sh
python3 -m evaluation.imgedit.evaluate_ascend910b --model instantir
```
