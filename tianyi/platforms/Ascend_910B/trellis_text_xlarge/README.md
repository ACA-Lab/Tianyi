# TRELLIS Text XLarge on Ascend 910B

The first run downloads [TRELLIS Text XLarge](https://huggingface.co/microsoft/TRELLIS-text-xlarge), the [mesh decoder](https://huggingface.co/JeffreyXiang/TRELLIS-image-large) and [CLIP](https://huggingface.co/diffusers/FLUX.1-dev-bnb-4bit).

```bash
bash tianyi/platforms/Ascend_910B/trellis_text_xlarge/run.sh --prompt "a wooden chair" --output /outputs/chair.obj
```

The [GSO evaluation](../../../../evaluation/gso_trellis_text/) downloads the [lamp and table references](https://huggingface.co/datasets/hugging-3d/google-scanned-objects) and uses eight steps per stage. Mean Chamfer-L1 was **0.074723**.

```bash
bash tianyi/platforms/Ascend_910B/trellis_text_xlarge/run.sh --evaluate
```
