# Shap-E Img2Img on COCO val2014

The fixed subset uses 25 COCO 2014 validation images and their paired caption annotations. It makes a 500-view run practical on one A100 and preserves the archived caption pool. The evaluator fetches the original JPEGs and captions, then generates 20 native 128×128 views per image with 64 steps, guidance 3 and seeds 42–66. [COCO downloads](https://cocodataset.org/#download)

CLIP ViT-L/14 ranks the 25 captions against each normalized mean view embedding. The archived R-Precision@1 was **0.16** (4/25). The evaluator also reports paired CLIPScore. These metrics measure semantic alignment between the rendered views and captions. [CLIP checkpoint](https://huggingface.co/openai/clip-vit-large-patch14)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/shap_e_img2img" \
  bash scripts/run_a100.sh a100-cu124-diffusers039-tr456 python -m evaluation.coco_shap_e.evaluate
```

## MetaX C500

Set `MUXI_RENDER_DEVICE` and use the shared C500 image. The C500 evaluator uses the same frozen COCO validation images, captions, seeds and CLIP scoring settings as A100.

~~~sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57 \
  bash scripts/run_muxic500.sh -m evaluation.coco_shap_e.evaluate_MUXIC500
~~~
