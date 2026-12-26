# FLUX Product Ad Backdrop on MLU590

[Product Ad Backdrop](https://huggingface.co/prithivMLmods/Flux-Product-Ad-Backdrop/tree/028ca04740642eb5f844323f7ee8070a428e4ee9)
is a LoRA for product photography. It uses the same FLUX.1-dev weights
and [sampling settings](../../../models/prithiv_flux_product_ad_backdrop/config.json)
as the [A100 runner](../../../models/prithiv_flux_product_ad_backdrop/README.md).
Inference runs in BF16 on one MLU590. Each component moves onto the
card when needed.

## Generate an image

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_product_ad_backdrop/run.sh \
    --prompt 'Product Ad, an amber glass bottle on a stone pedestal' \
    --seed 42 --output /outputs/bottle.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and CPU seeds 42–141. Each image uses 28 FlowMatch Euler steps
at 768 × 1024 with guidance 3.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_product_ad_backdrop
```
