# TRELLIS Text Large on Ascend 910B

The first run downloads [TRELLIS Text Large](https://huggingface.co/microsoft/TRELLIS-text-large), the [mesh decoder](https://huggingface.co/JeffreyXiang/TRELLIS-image-large) and [CLIP](https://huggingface.co/diffusers/FLUX.1-dev-bnb-4bit).

```bash
bash tianyi/platforms/Ascend_910B/trellis_text_large/run.sh --prompt "a wooden chair" --output /outputs/chair.obj
```

The [GSO evaluation](../../../../evaluation/gso_trellis_text/) downloads the [lamp and table references](https://huggingface.co/datasets/hugging-3d/google-scanned-objects) and uses eight steps per stage. Mean Chamfer-L1 was **0.070190**.

```bash
bash tianyi/platforms/Ascend_910B/trellis_text_large/run.sh --evaluate
```
