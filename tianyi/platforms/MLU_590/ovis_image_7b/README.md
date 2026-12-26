# Ovis-Image-7B on MLU590

[Ovis-Image-7B](https://huggingface.co/ATH-MaaS/Ovis-Image-7B/tree/41be1c5821a92c970d63d7eb595a2fd3fe32b22e) is a text-to-image model designed to render readable text in images. The launcher downloads the pinned Hugging Face checkpoint. The A100 and MLU590 evaluation entries use BF16 with model CPU offload, 512 × 512 images, 20 FlowMatch Euler steps and guidance 4.0.

## Inference

```sh
bash tianyi/platforms/MLU_590/ovis_image_7b/run.sh --prompt 'a bakery window with the words FRESH BREAD' --seed 42 --output /outputs/bakery.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ovis_image_7b
```

The archived 100-prompt GenEval score was 0.91875 on both platforms.
