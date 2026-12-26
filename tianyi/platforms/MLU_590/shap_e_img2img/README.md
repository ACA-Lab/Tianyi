# Shap-E Img2Img on MLU590

[Shap-E Img2Img](https://huggingface.co/openai/shap-e-img2img) reconstructs a 3D object from one RGB image and renders 20 views around it. The first run downloads the FP16 weights and renderer from Hugging Face. Both platforms use [64 Heun steps and guidance 3](../../../models/shap_e_img2img/config.json).

## Inference

The command writes 20 PNGs at 128 × 128 to `outputs/turntable/`.

Example input · [mug.png](../../../models/shap_e_img2img/mug.png)

```bash
bash tianyi/platforms/MLU_590/shap_e_img2img/run.sh \
  --image /workspace/tianyi/models/shap_e_img2img/mug.png --seed 42 \
  --output /outputs/turntable
```

## Evaluation

```bash
python3 evaluation/coco_shap_e/evaluate_MLU590.py --model shap_e_img2img
```

The evaluator downloads 25 [COCO val2014](https://cocodataset.org/#download) images and captions. It generates views with seeds 42–66, then uses [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) on MLU590 to rank the captions against each object's mean view embedding. The correct caption ranked first for 4 of 25 images on both platforms (R-Precision@1 of 0.16).
