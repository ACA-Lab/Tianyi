# FLUX Product Ad Backdrop LoRA

[Product Ad Backdrop](https://huggingface.co/prithivMLmods/Flux-Product-Ad-Backdrop/tree/028ca04740642eb5f844323f7ee8070a428e4ee9)
adds a product photography style to
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The runner loads both in BF16. It moves each component onto the A100
when needed. Use `Product Ad` in the prompt for product shots.

## Generate an image

```bash
bash tianyi/models/prithiv_flux_product_ad_backdrop/run.sh \
    --prompt 'Product Ad, an amber glass bottle on a stone pedestal' \
    --seed 42 --output /outputs/bottle.png
```

## Evaluate

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged, with CPU seeds 42–141. The [sampling settings](config.json)
produce 768 × 1024 images in 28 FlowMatch Euler steps at guidance 3.5.
The CPU scorer rated 78/80 single-object and 18/20 two-object images
correct in the A100 reference run, for a mean category accuracy of **0.9375**.

```bash
python3 evaluation/geneval/evaluate.py --model prithiv_flux_product_ad_backdrop
```
